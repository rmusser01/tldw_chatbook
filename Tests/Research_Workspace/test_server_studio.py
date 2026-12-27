import asyncio
from dataclasses import replace

import pytest

from Tests.Research_Workspace.test_copy_models import LOCAL
from Tests.Research_Workspace.test_local_studio import FinishedGenerator
from Tests.Research_Workspace.test_local_studio import local_studio as local_studio
from Tests.Research_Workspace.test_studio_generation import request
from Tests.Research_Workspace.test_studio_models import ROUTE, SERVER, SOURCE
from tldw_chatbook.Research_Workspace.contracts import ResearchWorkspaceSummary
from tldw_chatbook.Research_Workspace.controller import ResearchWorkspaceCatalogState
from tldw_chatbook.Research_Workspace.copy_adapters import TextArtifactCopyOwner
from tldw_chatbook.Research_Workspace.copy_models import CopyOwnerRef, ResearchCopyItem
from tldw_chatbook.Research_Workspace.server_studio import ServerStudioAdapter
from tldw_chatbook.Research_Workspace.studio_models import WorkspaceOutputRef
from tldw_chatbook.Research_Workspace.studio_generation import (
    StudioCitation,
    StudioGeneratedOutput,
    StudioRetryUnavailable,
)
from tldw_chatbook.Research_Workspace.studio_service import ResearchStudioService
from tldw_chatbook.Research_Workspace.workspace_search import search_workspace
from tldw_chatbook.tldw_api.exceptions import APIConnectionError, APIResponseError

pytestmark = pytest.mark.asyncio


def server_request(kind="report", **updates):
    return replace(
        request(kind),
        workspace=SERVER,
        source_snapshot=(replace(SOURCE, ref=SERVER),),
        processing_route=replace(
            ROUTE,
            data_source="server",
            processor="server-chat",
            endpoint_class="server",
            remote=True,
        ),
        **updates,
    )


class _ArtifactServer:
    def __init__(self):
        self.saved = {}
        self.writes = []
        self.drop_provenance = False
        self.drop_version = False
        self.after_write = lambda: None
        self.exports = []

    async def list_workspace_artifacts(self, workspace_id):
        assert workspace_id == SERVER.workspace_id
        return list(self.saved.values())

    async def create_workspace_artifact(self, workspace_id, payload):
        assert workspace_id == SERVER.workspace_id
        self.writes.append(("create", payload.id))
        row = {
            **payload.model_dump(),
            "workspace_id": workspace_id,
            "version": 1,
            "review_state": "draft",
            "artifact_version_id": f"{payload.id}:v1",
        }
        if self.drop_provenance:
            row.pop("producer_metadata")
        if self.drop_version:
            row.pop("version")
        self.saved[payload.id] = row
        self.after_write()
        return row

    async def update_workspace_artifact(self, workspace_id, artifact_id, payload):
        assert workspace_id == SERVER.workspace_id
        row = self.saved[artifact_id]
        assert row["version"] == payload.version
        self.writes.append(("update", artifact_id, payload.version))
        row.update(payload.model_dump(exclude_unset=True), version=payload.version + 1)
        row["artifact_version_id"] = f"{artifact_id}:v{row['version']}"
        return row

    async def _request(self, method, path, *, json_data=None, params=None, headers=None):
        if method == "GET" and path.endswith("/study-outputs"):
            raise APIResponseError(404, "Not Found")
        assert method == "POST"
        artifact_id = path.split("/")[-2]
        assert (
            path
            == f"/api/v1/workspaces/{SERVER.workspace_id}/artifacts/{artifact_id}/exports"
        )
        assert json_data == {
            "format": "md",
            "artifact_version_id": self.saved[artifact_id]["artifact_version_id"],
        }
        self.exports.append(json_data)
        return {
            "workspace_id": SERVER.workspace_id,
            "artifact_id": artifact_id,
            "artifact_version_id": json_data["artifact_version_id"],
            "review_state": "accepted",
            "format": "md",
            "content_type": "text/markdown",
            "content": "Reviewed report",
            "bytes": 15,
        }


@pytest.mark.bootstrap_profile
async def test_server_studio_and_search_discover_copied_text(local_studio):
    server = _ArtifactServer()
    copy_owner = TextArtifactCopyOwner(
        local_studio.registry, local_studio.artifacts, lambda _ref: server
    )
    local_studio.registry.create_workspace(
        workspace_id=LOCAL.workspace_id, name="Local source"
    )
    record = await local_studio.artifacts.create_chatbook(
        name="Copied field report",
        metadata={
            "artifact_source": "research",
            "artifact_kind": "report",
            "content": "Exact copied text",
        },
    )
    local_studio.registry.link_membership(
        LOCAL.workspace_id,
        item_type="chatbook",
        item_id=record["id"],
        role="output",
        transfer_policy="copy",
    )
    item = ResearchCopyItem(
        CopyOwnerRef(LOCAL, "artifact", record["id"], version=1), "copy_content"
    )
    destination = await copy_owner.create_destination(
        item, await copy_owner.inspect_source(item.source), SERVER, "a" * 64
    )
    original = server.saved[destination.owner_id]
    server.saved["unrelated"] = {**original, "id": "unrelated"}
    studio = ServerStudioAdapter(lambda _ref: server)
    catalog = ResearchWorkspaceCatalogState(
        SERVER.data_source, 0, 0, (ResearchWorkspaceSummary(SERVER, "Destination"),)
    )

    hits = [
        hit async for hit in search_workspace(studio, catalog, "output:field report")
    ]
    assert [(hit.item_id, hit.title) for hit in hits] == [
        (destination.owner_id, "Copied field report")
    ]
    (output,) = (await studio.list_outputs(SERVER)).items
    assert output.owner_id == destination.owner_id
    assert output.source_snapshot == ()
    assert output.generation_fingerprint is None
    assert output.copy_provenance.source_revision == 1
    assert output.copy_provenance.item_key == "a" * 64
    assert (await studio.resolve_output(output))["content"] == "Exact copied text"
    assert original["producer_metadata"] == {
        "research_copy": {"item_key": "a" * 64, "source_revision": 1}
    }


async def test_server_studio_uses_canonical_artifact_versions_and_reloads_provenance():
    server = _ArtifactServer()

    def client_for(ref):
        assert ref == SERVER
        return server

    owner = ServerStudioAdapter(client_for)
    turn = server_request()
    body = StudioGeneratedOutput(
        "complete",
        text="A saved server report [S1].",
        citations=(StudioCitation("S1", turn.source_snapshot[0]),),
    )
    first = await owner.save(turn, body)
    assert first.status == "complete" and first.owner_version == 1
    assert await ServerStudioAdapter(client_for).save(turn, body) == first
    assert len(server.writes) == 1
    metadata = server.saved[first.owner_id]["producer_metadata"]["research_generation"]
    assert metadata["operation_id"] == turn.operation_id
    assert metadata["source_snapshot"][0]["catalog_item_id"] == SOURCE.catalog_item_id
    assert body.text not in repr(metadata)
    assert server.saved[first.owner_id]["producer_metadata"]["research_citations"] == [
        {
            "marker": "S1",
            "source_id": SOURCE.source_id,
            "catalog_item_id": SOURCE.catalog_item_id,
        }
    ]
    assert (await owner.list_outputs(SERVER)).items == (first,)
    assert (await owner.resolve_output(first))["content"] == body.text

    second = await owner.save(
        server_request(operation_id="replace-1"), body, replace_output=first
    )
    assert second.owner_id == first.owner_id and second.owner_version == 2
    with pytest.raises(ValueError, match="changed"):
        await owner.save(
            server_request(operation_id="replace-2"), body, replace_output=first
        )
    assert server.writes == [("create", first.owner_id), ("update", first.owner_id, 1)]


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("change", ("edited", "raced", "deleted"))
async def test_a_server_result_is_kept_when_its_target_changed(monkeypatch, change):
    server = _ArtifactServer()
    owner = ServerStudioAdapter(lambda _ref: server)
    first = await owner.save(
        server_request(), StudioGeneratedOutput("complete", text="First output")
    )
    generator = FinishedGenerator()
    service = ResearchStudioService(generator, owner)
    later = server_request(operation_id="later")

    async def unavailable(_workspace_id):
        raise APIConnectionError("offline")

    with monkeypatch.context() as broken:
        broken.setattr(server, "list_workspace_artifacts", unavailable)
        with pytest.raises(APIConnectionError):
            await service.generate(
                later, lambda _chunk: None, asyncio.Event(), replace_output=first
            )
    if change == "edited":
        await owner.edit_output(first, "Edited elsewhere")
    elif change == "deleted":
        del server.saved[first.owner_id]
    else:

        async def edited_first(_workspace_id, artifact_id, _payload):
            server.saved[artifact_id].update(version=2, content="Edited elsewhere")
            raise APIResponseError(409, "Conflict")

        monkeypatch.setattr(server, "update_workspace_artifact", edited_first)

    saved = await service.retry(SERVER, "later")
    assert saved.owner_id != first.owner_id
    assert server.saved[saved.owner_id]["content"] == "Paid result"
    if change != "deleted":
        assert server.saved[first.owner_id]["content"] == "Edited elsewhere"
    metadata = server.saved[saved.owner_id]["producer_metadata"]
    assert metadata["research_generation"].get("supersedes_owner_id") == (
        None if change == "deleted" else first.owner_id
    )
    assert generator.calls == 1 and service.attempt(later).target_changed


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    ("change", "role", "kind"),
    (
        ("edited", "replace_output", "report"),
        ("deleted", "replace_output", "report"),
        ("deleted", "supersedes", "report"),
        ("deleted", "supersedes", "slides"),
    ),
)
async def test_retry_finds_the_new_output_when_its_save_reply_was_lost(
    monkeypatch, change, role, kind
):
    from types import SimpleNamespace

    from tldw_chatbook.Research_Workspace import server_studio

    server = _ArtifactServer()
    owner = ServerStudioAdapter(lambda _ref: server)
    result = StudioGeneratedOutput("complete", text="First output")
    generator = FinishedGenerator()
    if kind == "slides":
        deck = "0b9c5a52-6a86-4c1b-9a35-3a3f0a6f1c11"
        result = StudioGeneratedOutput("complete", native_owner=(deck, 1))
        generator = owner

        async def generate(_client, _requested, _cancel):
            return result

        async def presentation(_deck):
            return SimpleNamespace(
                id=deck,
                version=1,
                deleted=False,
                source_type="media",
                source_ref=SOURCE.catalog_item_id,
                model_dump=lambda **_: {"title": "Slides"},
            )

        server.get_presentation = presentation
        monkeypatch.setattr(server_studio, "generate_native_slides", generate)
    first = await owner.save(replace(server_request(), output_kind=kind), result)
    service = ResearchStudioService(generator, owner)
    later = replace(server_request(operation_id="later"), output_kind=kind)
    if change == "edited":
        await owner.edit_output(first, "Edited elsewhere")
    else:
        server.saved.clear()
    create = server.create_workspace_artifact

    async def saved_without_a_reply(*args):
        await create(*args)
        raise APIConnectionError("reply lost")

    with monkeypatch.context() as broken:
        broken.setattr(server, "create_workspace_artifact", saved_without_a_reply)
        with pytest.raises(APIConnectionError):
            await service.generate(
                later, lambda _chunk: None, asyncio.Event(), **{role: first}
            )
    kept = set(server.saved)
    saved = await service.retry(SERVER, "later")
    assert set(server.saved) == kept
    assert kind == "slides" or saved.owner_id in kept
    assert not service.attempt(later).unsaved_result


async def test_server_output_requires_a_confirmed_owner_receipt_and_scoped_authority():
    server = _ArtifactServer()
    owner = ServerStudioAdapter(lambda _ref: server)
    server.drop_provenance = True
    with pytest.raises(ValueError, match="confirm.*provenance"):
        await owner.save(
            server_request(),
            StudioGeneratedOutput("complete", text="Unconfirmed content"),
        )
    with pytest.raises(ValueError, match="Server workspace"):
        await owner.save(
            request(), StudioGeneratedOutput("complete", text="Local content")
        )
    assert (await owner.list_outputs(SERVER)).items == ()


async def test_server_output_requires_a_proven_version_and_current_profile_after_write():
    server = _ArtifactServer()
    current = server
    owner = ServerStudioAdapter(lambda _ref: current)
    generated = StudioGeneratedOutput("complete", text="Unconfirmed")
    server.drop_version = True
    with pytest.raises(ValueError, match="revision"):
        await owner.save(server_request(), generated)
    server.drop_version = False

    def switch_client():
        nonlocal current
        current = _ArtifactServer()

    server.after_write = switch_client
    server.saved.clear()
    with pytest.raises(ValueError, match="selected server changed"):
        await owner.save(server_request(), generated)
    assert len(server.saved) == 1 and not current.saved


async def test_server_output_rejects_unselected_citations_before_writing():
    server = _ArtifactServer()
    owner = ServerStudioAdapter(lambda _ref: server)
    with pytest.raises(ValueError, match="citation"):
        await owner.save(
            server_request(),
            StudioGeneratedOutput(
                "complete",
                text="Foreign [S1]",
                citations=(StudioCitation("S1", SOURCE),),
            ),
        )
    assert not server.writes


async def test_server_export_requires_an_accepted_exact_version_and_edit_reopens_review():
    server = _ArtifactServer()
    owner = ServerStudioAdapter(lambda _ref: server)
    artifact = await owner.save(
        server_request(), StudioGeneratedOutput("complete", text="One report")
    )
    with pytest.raises(ValueError, match="accept"):
        await owner.export_output(artifact, "markdown")
    assert server.exports == []
    await owner.accept_output(artifact)
    (accepted,) = (await owner.list_outputs(SERVER)).items
    assert accepted.owner_version == artifact.owner_version + 1
    assert await owner.export_output(accepted, "markdown") == b"Reviewed report"
    with pytest.raises(ValueError, match="current version"):
        await owner.export_output(artifact, "markdown")
    await owner.edit_output(accepted, "New text")
    (edited,) = (await owner.list_outputs(SERVER)).items
    with pytest.raises(ValueError, match="accept"):
        await owner.export_output(edited, "markdown")
    assert len(server.exports) == 1


async def test_native_workspace_data_tables_confirm_and_recover_the_canonical_owner():
    import asyncio
    from uuid import UUID

    from tldw_chatbook.Research_Workspace.studio_service import ResearchStudioService

    native_id = str(UUID(int=44))
    source = replace(SOURCE, ref=SERVER, catalog_item_id="17", catalog_item_version=3, association_version=2)
    route = replace(ROUTE, data_source="server", processor="server-chat", endpoint_class="server")

    class TablesServer(_ArtifactServer):
        def __init__(self):
            super().__init__()
            self.launches = []
            self.detail = {"uuid": native_id, "name": "Native table", "prompt": "Extract", "version": 4,
                           "status": "ready", "row_count": 1, "workspace_tag": f"workspace:{SERVER.workspace_id}"}

        async def _request(self, method, path, *, json_data=None, params=None, headers=None):
            if path.endswith("/research-data-tables"):
                if method == "GET":
                    assert params == {"provider": route.provider, "model": route.model}
                    return {**params, "contract": "research-workspace-data-tables.v1",
                            "available": True, "max_sources": 20}
                self.launches.append(json_data)
                assert json_data["sources"][0]["catalog_item_version"] == 3
                assert json_data["sources"][0]["catalog_item_id"] == 17
                return {"job_id": 54, "job_uuid": str(UUID(int=54)), "status": "completed",
                        "table": self.detail, "publication_status": "ready", "published_version": 4}
            if path.endswith(f"/data-tables/{native_id}"):
                return {"table": self.detail, "columns": [], "rows": [], "sources": [],
                        "rows_limit": 12, "rows_offset": 0}
            return await super()._request(method, path, json_data=json_data, params=params, headers=headers)

    server = TablesServer()
    adapter = ServerStudioAdapter(lambda ref: server)
    caps = await adapter.native_capabilities(SERVER, route, (source,), "r1")
    assert caps["generate_data_table"].available
    req = replace(
        server_request(), output_kind="data_table", source_snapshot=(source,), processing_route=route,
    )
    studio = ResearchStudioService(None, adapter)

    def lost_after_write():
        raise RuntimeError("lost link response")

    server.after_write = lost_after_write
    with pytest.raises(RuntimeError, match="lost link"):
        await studio.generate(req, lambda _: None, asyncio.Event())
    saved = await studio.retry(req.workspace, req.operation_id)
    assert len(server.launches) == len(server.writes) == 1
    assert saved.owner_id == native_id and saved.owner_version == 4
    [link] = server.saved.values()
    assert not link["content"]
    assert link["producer_metadata"]["research_native_owner"]["owner_id"] == native_id
    assert (await adapter.resolve_output(saved))["table"]["uuid"] == native_id
    server.detail["version"] += 1
    # Edited on the Server: it still exists, so it must not look deleted.
    assert (await adapter.resolve_output(saved))["owner_state"] == "changed"
    with pytest.raises(ValueError, match="still available"):
        await adapter.unlink_output(saved)
    with pytest.raises(ValueError, match="current native Data Table"):
        await adapter.export_output(saved, "csv")
    assert (await adapter.list_outputs(SERVER)).items == (saved,)


async def test_native_slides_save_one_version_and_do_not_repeat_an_unconfirmed_launch():
    import asyncio
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from uuid import UUID

    from tldw_chatbook.Research_Workspace.studio_models import ResearchGenerationConfig
    from tldw_chatbook.Research_Workspace.studio_service import ResearchStudioService
    from tldw_chatbook.tldw_api.exceptions import APIConnectionError
    from tldw_chatbook.tldw_api.slides_schemas import PresentationResponse

    native_id = str(UUID(int=67))
    source = replace(SOURCE, ref=SERVER, catalog_item_id="42", catalog_item_version=3, association_version=2)
    route = replace(ROUTE, data_source="server", processor="server-chat", endpoint_class="server")

    class SlidesServer(_ArtifactServer):
        def __init__(self):
            super().__init__()
            self.launches = []
            self.drop = True
            self.drop_unlink = False
            self.native = PresentationResponse(
                id=native_id, title="Native Slides", source_type="media", source_ref="42",
                deleted=False, version=1, client_id="1", created_at=datetime.now(timezone.utc),
                last_modified=datetime.now(timezone.utc), slides=[{"order": 0, "layout": "title"}],
                visual_style_id="style-a", visual_style_scope="builtin",
            )

        async def get_presentation(self, owner_id):
            assert owner_id == native_id
            if self.native.deleted:
                raise APIResponseError(404, "Not Found")
            return self.native

        async def delete_presentation(self, owner_id, *, if_match):
            assert (owner_id, if_match) == (native_id, 'W/"v1"')
            self.writes.append(("delete_native", owner_id))
            self.native = self.native.model_copy(update={"deleted": True, "version": 2})
            return self.native

        async def update_workspace_artifact(self, workspace_id, artifact_id, payload):
            assert self.native.deleted
            assert payload.status == "unlinked" and payload.version == 1
            if self.drop_unlink:
                raise APIResponseError(503, "Please retry")
            return await super().update_workspace_artifact(workspace_id, artifact_id, payload)

        async def generate_presentation_from_media(self, payload):
            self.launches.append(payload)
            if self.drop:
                raise APIConnectionError("lost response")
            return self.native

        async def list_workspace_sources(self, workspace_id):
            return [{"id": source.source_id, "media_id": 42, "version": 2, "selected": True}]

        async def get_workspace_source_status(self, workspace_id):
            return {"sources": [{"id": source.source_id, "media_id": 42, "catalog_item_version": 3}]}

        async def get_slides_health(self):
            return SimpleNamespace(status="ok")

        async def get_llm_provider(self, provider):
            return SimpleNamespace(name=provider, is_configured=True, availability="enabled", models=[route.model])

        async def _request(self, method, path, *, json_data=None, params=None, headers=None):
            if path.endswith("/research-data-tables"):
                raise APIResponseError(503, "Unavailable")
            if path.endswith("/slides/capabilities"):
                return {"schema_version": 1, "generation_modes": {
                    "structured_slides": {"enabled": True, "transport": "existing_source_endpoints"},
                }}
            return await super()._request(method, path, json_data=json_data, params=params, headers=headers)

    server = SlidesServer()
    owner = ServerStudioAdapter(lambda ref: server)
    caps = await owner.native_capabilities(SERVER, route, (source,), "r1")
    assert caps["generate_presentation_from_media"].available
    assert not caps["generate_data_table"].available
    req = replace(
        server_request(), output_kind="slides", source_snapshot=(source,), processing_route=route,
        generation=ResearchGenerationConfig(slides_visual_style=("style-a", "builtin")),
    )
    studio = ResearchStudioService(None, owner)
    with pytest.raises(ValueError, match="could not confirm whether"):
        await studio.generate(req, lambda _: None, asyncio.Event())
    with pytest.raises(ValueError, match="could not confirm whether"):
        await studio.retry(req.workspace, req.operation_id)
    assert len(server.launches) == 1
    assert not server.saved

    server.drop = False
    registered = await studio.generate(replace(req, operation_id="regenerated"), lambda _: None, asyncio.Event())
    assert (registered.owner_id, registered.owner_version) == (native_id, 1)
    assert (server.launches[-1].media_id, server.launches[-1].visual_style_id) == (42, "style-a")
    assert (await owner.resolve_output(registered))["slides"]
    assert not next(iter(server.saved.values()))["content"]
    with pytest.raises(ValueError, match="version changed"):
        await owner.delete_output(replace(registered, owner_version=2))
    with pytest.raises(ValueError, match="still available"):
        await owner.unlink_output(registered)
    artifact_id = next(iter(server.saved))
    server.drop_unlink = True
    with pytest.raises(ValueError, match="deleted.*Remove missing link"):
        await owner.delete_output(registered)
    assert (await owner.list_outputs(SERVER)).items == (registered,)
    assert await owner.resolve_output(registered) is None
    server.drop_unlink = False
    reopened = ServerStudioAdapter(lambda ref: server)
    await reopened.unlink_output(registered)
    assert server.writes[-2:] == [("delete_native", native_id), ("update", artifact_id, 1)]
    assert server.saved[artifact_id]["status"] == "unlinked"
    assert not (await reopened.list_outputs(SERVER)).items


async def test_one_unreadable_output_does_not_hide_the_rest_of_the_history():
    server = _ArtifactServer()
    owner = ServerStudioAdapter(lambda _ref: server)
    turn = server_request()
    kept = await owner.save(turn, StudioGeneratedOutput("complete", text="Kept"))
    other = await owner.save(
        server_request(operation_id="output-2"),
        StudioGeneratedOutput("complete", text="Written by a newer client"),
    )
    server.saved[other.owner_id]["status"] = "archived"
    assert (await owner.list_outputs(SERVER)).items == (kept,)
    with pytest.raises(ValueError):
        await owner.resolve_output(other)


async def test_slides_saved_during_a_server_change_are_not_generated_twice(monkeypatch):
    import asyncio

    from tldw_chatbook.Research_Workspace import server_studio

    clients = [_ArtifactServer(), _ArtifactServer()]
    active = clients[0]
    launches = []

    async def generate(client, requested, cancel):
        nonlocal active
        launches.append(client)
        active = clients[1]
        return StudioGeneratedOutput("complete", native_owner=("deck", 1))

    monkeypatch.setattr(server_studio, "generate_native_slides", generate)
    owner = ServerStudioAdapter(lambda _ref: active)
    turn = replace(server_request(), output_kind="slides")
    for _ in range(2):
        with pytest.raises(server_studio.SlidesSubmissionUnconfirmed):
            await owner.generate_native(turn, cancel_event=asyncio.Event())
    assert len(launches) == 1


@pytest.mark.parametrize("change", ("edited", "deleted"))
async def test_retry_ends_when_a_native_output_changed_before_it_was_linked(
    monkeypatch, change
):
    from types import SimpleNamespace

    from tldw_chatbook.Research_Workspace import server_studio

    launches, deck = [], "0b9c5a52-6a86-4c1b-9a35-3a3f0a6f1c11"

    async def generate(_client, _requested, _cancel):
        launches.append(True)
        return StudioGeneratedOutput("complete", native_owner=(deck, 1))

    async def presentation(_deck):
        return SimpleNamespace(
            id=deck,
            version=2,
            deleted=change == "deleted",
            source_type="media",
            source_ref="media-1",
        )

    server = _ArtifactServer()
    server.get_presentation = presentation
    monkeypatch.setattr(server_studio, "generate_native_slides", generate)
    owner = ServerStudioAdapter(lambda _ref: server)
    service = ResearchStudioService(owner, owner)
    turn = replace(server_request(), output_kind="slides")
    with pytest.raises(StudioRetryUnavailable, match="Look for it there"):
        await service.generate(turn, lambda _chunk: None, asyncio.Event())
    assert len(launches) == 1 and server.saved == {}
    assert service.pending(SERVER) is None and not service.attempt(turn).unsaved_result


async def test_native_generation_and_delete_check_their_own_policy_action():
    import asyncio

    class Denied(Exception):
        pass

    class Policy:
        def require_allowed(self, *, action_id):
            if action_id.startswith("outputs.artifacts."):
                raise Denied(action_id)

    server = _ArtifactServer()
    owner = ServerStudioAdapter(lambda _ref: server, policy_enforcer=Policy())
    with pytest.raises(Denied, match="create"):
        await owner.generate_native(
            replace(server_request(), output_kind="slides"), cancel_event=asyncio.Event()
        )
    turn = server_request()
    slides = WorkspaceOutputRef(
        SERVER,
        "slides",
        "server_slides",
        "deck",
        1,
        turn.source_snapshot,
        turn.generation.fingerprint,
        "complete",
    )
    with pytest.raises(Denied, match="delete"):
        await owner.delete_output(slides)
    assert not server.writes


async def test_an_unreadable_study_output_does_not_move_the_others_between_pages():
    from tldw_chatbook.Research_Workspace.contracts import BoundedPageResult
    from tldw_chatbook.Research_Workspace.copy_catalog import capture_copy_candidates
    from tldw_chatbook.Research_Workspace.studio_provenance import generation_metadata

    class StudyServer(_ArtifactServer):
        async def _request(self, method, path, *, params=None, **_kwargs):
            assert method == "GET" and path.endswith("/study-outputs")
            limit, offset = params["limit"], params["offset"]
            return {
                "contract": "research-study.v1",
                "items": self.rows[offset : offset + limit],
                "limit": limit,
                "offset": offset,
                "total": len(self.rows),
            }

    generation = generation_metadata(server_request("flashcards"), None)[
        "research_generation"
    ]
    server = StudyServer()
    server.rows = [
        {
            "workspace_id": SERVER.workspace_id,
            "owner_id": owner_id,
            "version": 1,
            "name": f"Deck {owner_id}",
            "created_at": "2026-12-10T00:00:00Z",
            "generation": generation
            if owner_id > 1
            else {**generation, "from_a_newer_client": 1},
        }
        for owner_id in range(1, 121)
    ]
    readable = {str(owner_id) for owner_id in range(2, 121)}
    owner = ServerStudioAdapter(lambda _ref: server)

    seen = []
    for offset in range(0, 120, 20):
        page = await owner.list_outputs(SERVER, limit=20, offset=offset)
        assert (page.total, page.has_more) == (120, offset < 100)
        seen += [output.owner_id for output in page.items]
    assert len(seen) == len(readable) and set(seen) == readable

    class Port:
        list_output_records = owner.list_output_records
        list_outputs = owner.list_outputs

        async def list_sources(self, ref, *, limit, offset):
            return BoundedPageResult((), limit, offset, 0, False)

        async def list_notes(self, ref, page):
            return BoundedPageResult((), page.limit, page.offset, 0, False)

    from tldw_chatbook.Research_Workspace.workspace_search import _output_titles

    titles = [title async for _output, title in _output_titles(Port(), SERVER)]
    assert len(titles) == len(readable)
    # A copy that quietly left one out would look complete.
    with pytest.raises(ValueError, match="cannot read 1 saved Studio output"):
        await capture_copy_candidates(Port(), SERVER)
    server.rows[0]["generation"] = generation
    copied = await capture_copy_candidates(Port(), SERVER)
    assert {item.source.owner_id for item in copied} == readable | {"1"}


async def test_slides_are_not_repeated_when_the_server_becomes_unavailable(monkeypatch):
    import asyncio

    from tldw_chatbook.Research_Workspace import server_studio
    from tldw_chatbook.Research_Workspace.contracts import (
        CapabilityUnavailableError,
        ResearchCapability,
    )

    server, launches, online = _ArtifactServer(), [], True

    def client_for(_ref):
        if not online:
            raise CapabilityUnavailableError(
                ResearchCapability(False, "offline", "Server is offline.", "server")
            )
        return server

    async def generate(client, requested, cancel):
        nonlocal online
        launches.append(client)
        online = False
        return StudioGeneratedOutput("complete", native_owner=("deck", 1))

    monkeypatch.setattr(server_studio, "generate_native_slides", generate)
    owner = ServerStudioAdapter(client_for)
    turn = replace(server_request(), output_kind="slides")
    for _ in range(2):
        online = True
        with pytest.raises(server_studio.SlidesSubmissionUnconfirmed):
            await owner.generate_native(turn, cancel_event=asyncio.Event())
    assert len(launches) == 1


async def test_native_reads_check_the_detail_policy_action():
    class Denied(Exception):
        pass

    class Policy:
        def require_allowed(self, *, action_id):
            if action_id == "outputs.artifacts.detail.server":
                raise Denied(action_id)

    turn = server_request()
    slides = WorkspaceOutputRef(
        SERVER,
        "slides",
        "server_slides",
        "deck",
        1,
        turn.source_snapshot,
        turn.generation.fingerprint,
        "complete",
    )
    owner = ServerStudioAdapter(lambda _ref: _ArtifactServer(), policy_enforcer=Policy())
    with pytest.raises(Denied):
        await owner._native_detail(slides, _ArtifactServer())


@pytest.mark.parametrize(
    ("association", "catalog"), [(2, 3), (5, 3), (2, 4)], ids=["same", "toggled", "new"]
)
async def test_slides_are_linked_when_the_sources_change_during_the_request(
    association, catalog
):
    """The deck exists and is paid for. A later source change is only a warning."""
    import asyncio
    from types import SimpleNamespace

    from tldw_chatbook.Research_Workspace.server_slides import generate_native_slides
    from tldw_chatbook.Research_Workspace.studio_models import ResearchGenerationConfig

    source = replace(
        SOURCE,
        ref=SERVER,
        catalog_item_id="42",
        catalog_item_version=3,
        association_version=2,
    )

    class Client:
        version = association

        async def generate_presentation_from_media(self, _payload):
            self.version += 1
            return SimpleNamespace(
                id="deck",
                version=1,
                deleted=False,
                source_type="media",
                source_ref="42",
                slides=[{"order": 0}],
                visual_style_id=None,
                visual_style_scope=None,
            )

        async def list_workspace_sources(self, _workspace_id):
            return [
                {
                    "id": source.source_id,
                    "media_id": 42,
                    "version": self.version,
                    "selected": True,
                }
            ]

        async def get_workspace_source_status(self, _workspace_id):
            return {
                "sources": [
                    {
                        "id": source.source_id,
                        "media_id": 42,
                        "catalog_item_version": catalog,
                    }
                ]
            }

    turn = replace(
        server_request(),
        output_kind="slides",
        source_snapshot=(source,),
        generation=ResearchGenerationConfig(),
    )
    if catalog != source.catalog_item_version:
        # Retry sends the same captured version, so it could never succeed.
        with pytest.raises(StudioRetryUnavailable):
            await generate_native_slides(Client(), turn, asyncio.Event())
        return
    generated = await generate_native_slides(Client(), turn, asyncio.Event())
    assert generated.native_owner == ("deck", 1)


async def test_a_failed_data_table_job_does_not_offer_a_useless_retry():
    import asyncio
    from uuid import UUID

    from tldw_chatbook.Research_Workspace.studio_service import ResearchStudioService

    source = replace(
        SOURCE,
        ref=SERVER,
        catalog_item_id="17",
        catalog_item_version=3,
        association_version=2,
    )

    class FailedTables(_ArtifactServer):
        async def _request(
            self, method, path, *, json_data=None, params=None, headers=None
        ):
            assert path.endswith("/research-data-tables") and method == "POST"
            return {
                "job_id": 54,
                "job_uuid": str(UUID(int=54)),
                "status": "failed",
                "table": {
                    "uuid": str(UUID(int=44)),
                    "name": "Native table",
                    "prompt": "Extract",
                    "version": 1,
                    "status": "failed",
                    "row_count": 0,
                    "workspace_tag": f"workspace:{SERVER.workspace_id}",
                },
                "publication_status": "pending",
                "published_version": None,
            }

    studio = ResearchStudioService(
        None, ServerStudioAdapter(lambda _ref: FailedTables())
    )
    turn = replace(
        server_request(), output_kind="data_table", source_snapshot=(source,)
    )
    with pytest.raises(StudioRetryUnavailable):
        await studio.generate(turn, lambda _: None, asyncio.Event())
    assert studio.pending(SERVER) is None


async def test_one_failing_server_endpoint_leaves_the_other_owners_usable():
    class NoStudy(_ArtifactServer):
        failing = False

        async def _request(self, method, path, **_kwargs):
            if self.failing:
                raise APIResponseError(503, "Unavailable")
            raise APIResponseError(404, "Not Found")

    server = NoStudy()
    owner = ServerStudioAdapter(lambda _ref: server)
    saved = await owner.save(
        server_request(), StudioGeneratedOutput("complete", text="Saved report")
    )
    server.failing = True
    assert await owner.study_available(SERVER) is None
    page, records = await owner.list_output_records(SERVER)
    assert page.items == (saved,) and page.total is None
    catalog = ResearchWorkspaceCatalogState(
        SERVER.data_source, 0, 0, (ResearchWorkspaceSummary(SERVER, "Study"),)
    )
    hits = []
    with pytest.raises(ValueError, match="could not be read"):
        async for hit in search_workspace(owner, catalog, "output: observatory"):
            hits.append(hit.output)
    assert hits == [saved]
    assert records[saved]["content"] == "Saved report"
    # Copy must not treat the part that was read as the complete list.
    with pytest.raises(ValueError, match="could not be read"):
        await owner.list_outputs(SERVER)


async def test_a_bad_data_tables_reply_does_not_disable_slides_and_speech(monkeypatch):
    from tldw_chatbook.Research_Workspace import server_studio

    class BadTables(_ArtifactServer):
        async def _request(self, _method, path, **_kwargs):
            assert path.endswith("/research-data-tables")
            return {
                "contract": "research-workspace-data-tables.v1",
                "available": "sometimes",
            }

    async def ready(*_args, **_kwargs):
        return True

    async def voices(*_args, **_kwargs):
        return ("voice",)

    server = BadTables()
    owner = ServerStudioAdapter(lambda _ref: server)
    monkeypatch.setattr(server_studio, "slides_available", ready)
    monkeypatch.setattr(owner, "speech_choices", voices)
    turn = server_request()
    capabilities = await owner.native_capabilities(
        SERVER, turn.processing_route, turn.source_snapshot, "r1"
    )
    assert not capabilities["generate_data_table"].available
    assert capabilities["generate_presentation_from_media"].available
    assert any(
        row.available
        for name, row in capabilities.items()
        if "audio" in name or "speech" in name
    )


@pytest.mark.parametrize("answer", ["refused", "lost-launch", "lost-poll"])
async def test_data_table_retry_follows_what_the_server_can_continue(answer):
    import asyncio
    from uuid import UUID

    from tldw_chatbook.Research_Workspace.studio_service import ResearchStudioService
    from tldw_chatbook.tldw_api.exceptions import APIConnectionError

    source = replace(
        SOURCE,
        ref=SERVER,
        catalog_item_id="17",
        catalog_item_version=3,
        association_version=2,
    )

    class Tables(_ArtifactServer):
        async def _request(self, method, path, **_kwargs):
            if method == "POST" and answer == "refused":
                raise APIResponseError(409, "workspace_table_source_changed")
            if method == "GET" or answer == "lost-launch":
                raise APIConnectionError("connection lost")
            return {
                "job_id": 54,
                "job_uuid": str(UUID(int=54)),
                "status": "queued",
                "table": {
                    "uuid": str(UUID(int=44)),
                    "name": "Native table",
                    "prompt": "Extract",
                    "version": 1,
                    "status": "queued",
                    "row_count": 0,
                    "workspace_tag": f"workspace:{SERVER.workspace_id}",
                },
                "publication_status": None,
                "published_version": None,
            }

    studio = ResearchStudioService(None, ServerStudioAdapter(lambda _ref: Tables()))
    turn = replace(
        server_request(), output_kind="data_table", source_snapshot=(source,)
    )
    with pytest.raises(ValueError):
        await studio.generate(turn, lambda _: None, asyncio.Event())
    if answer == "refused":
        assert studio.pending(SERVER) is None
        return
    # A later run that keeps nothing must not hide the job.
    with pytest.raises(AttributeError):
        await studio.generate(
            server_request(operation_id="later"), lambda _: None, asyncio.Event()
        )
    pending = studio.pending(SERVER)
    assert pending.request == turn and pending.resumable
