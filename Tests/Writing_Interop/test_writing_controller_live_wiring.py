from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.UI.Writing_Modules.writing_controller import (
    SingleFlightSceneSaver,
    WritingController,
)
from tldw_chatbook.Writing_Interop.local_writing_service import LocalWritingService
from tldw_chatbook.Writing_Interop.server_writing_service import (
    REASON_DIRECT_MANUSCRIPT_SCENE,
    REASON_SCENE_REPARENT,
    REASON_TRASH_RESTORE,
    REASON_VERSION_HISTORY,
)
from tldw_chatbook.Writing_Interop.writing_scope_service import WritingScopeService


@pytest.mark.asyncio
async def test_controller_end_to_end_on_real_local_scope_service(tmp_path: Path) -> None:
    local = LocalWritingService(tmp_path / "writing.sqlite")
    scope = WritingScopeService(local_service=local, server_service=None)
    ctrl = WritingController(scope)
    try:
        proj = await ctrl.create_project("local", title="Harbor Novel")
        projects = await ctrl.load_projects("local")
        assert [p["id"] for p in projects] == [proj["id"]]

        ms = await ctrl.create_child("local", {"kind": "project", "id": proj["id"]}, {"title": "Book I"})
        ch = await ctrl.create_child(
            "local",
            {"kind": "manuscript", "id": ms["id"], "project_id": proj["id"]},
            {"title": "Chapter 1"},
        )
        sc = await ctrl.create_child(
            "local",
            {"kind": "chapter", "id": ch["id"], "project_id": proj["id"]},
            {"title": "Opening", "content_markdown": "First line."},
        )

        structure = await ctrl.load_project_structure("local", proj["id"])
        assert structure["manuscripts"][0]["chapters"][0]["scenes"][0]["id"] == sc["id"]

        saved = await ctrl.save_scene(
            "local", sc["id"], "Updated prose here.", expected_version=sc["version"]
        )
        assert saved["content_markdown"] == "Updated prose here."
        assert saved["version"] == sc["version"] + 1

        ver = await ctrl.create_version("local", "scene", sc["id"], label="v1")
        assert ver["version_number"] == 1
        versions = await ctrl.list_versions("local", "scene", sc["id"])
        assert len(versions) == 1

        saved2 = await ctrl.save_scene(
            "local", sc["id"], "Second draft.", expected_version=saved["version"]
        )
        restored = await ctrl.restore_version(
            "local", "scene", sc["id"], ver["version_number"], expected_version=saved2["version"]
        )
        assert restored["content_markdown"] == "Updated prose here."

        assert await ctrl.delete_entity("local", "scene", sc["id"], expected_version=restored["version"])
        trash = await ctrl.list_trash("local", entity_type="scene")
        assert any(item["id"] == sc["id"] for item in trash)
        undeleted = await ctrl.restore_deleted("local", "scene", sc["id"])
        assert undeleted["deleted"] is False
    finally:
        local.close()


@pytest.mark.asyncio
async def test_controller_rejects_unknown_metadata_fields(tmp_path: Path) -> None:
    local = LocalWritingService(tmp_path / "writing.sqlite")
    scope = WritingScopeService(local_service=local, server_service=None)
    ctrl = WritingController(scope)
    try:
        proj = await ctrl.create_project("local", title="Test")
        with pytest.raises(ValueError, match="Unsupported field"):
            await ctrl.save_metadata(
                "local", "project", proj["id"], {"id; DROP TABLE writing_projects": "x"}, expected_version=proj["version"]
            )
    finally:
        local.close()


@pytest.mark.asyncio
async def test_single_flight_saver_coalesces_concurrent_edits_without_version_conflict(tmp_path: Path) -> None:
    local = LocalWritingService(tmp_path / "writing.sqlite")
    scope = WritingScopeService(local_service=local, server_service=None)
    ctrl = WritingController(scope)
    try:
        proj = await ctrl.create_project("local", title="Novel")
        ms = await ctrl.create_child("local", {"kind": "project", "id": proj["id"]}, {"title": "Book"})
        ch = await ctrl.create_child("local", {"kind": "manuscript", "id": ms["id"], "project_id": proj["id"]}, {"title": "Ch1"})
        sc = await ctrl.create_child("local", {"kind": "chapter", "id": ch["id"], "project_id": proj["id"]}, {"title": "S1", "content_markdown": "v0"})

        buffer = {"text": "draft 1"}
        saver = SingleFlightSceneSaver(ctrl)
        started = asyncio.Event()
        release = asyncio.Event()
        orig_save = ctrl.save_scene

        async def slow_first_save(source, scene_id, content_markdown, *, expected_version=None):
            if content_markdown == "draft 1":
                started.set()
                await release.wait()
            return await orig_save(source, scene_id, content_markdown, expected_version=expected_version)

        ctrl.save_scene = slow_first_save  # type: ignore[method-assign]
        t1 = asyncio.create_task(
            saver.flush("local", sc["id"], lambda: buffer["text"], expected_version=sc["version"])
        )
        await started.wait()
        # Edit arrives mid-flight while save #1 is running
        buffer["text"] = "draft 2 final"
        saver.mark_dirty(sc["id"])
        release.set()
        final_record = await t1
        assert final_record is not None
        assert final_record["content_markdown"] == "draft 2 final"
        assert final_record["version"] == sc["version"] + 2
    finally:
        local.close()


@pytest.mark.asyncio
async def test_controller_runs_local_sqlite_off_event_loop_thread(tmp_path: Path) -> None:
    local = LocalWritingService(tmp_path / "writing.sqlite")
    scope = WritingScopeService(local_service=local, server_service=None)
    ctrl = WritingController(scope)
    loop_tid = threading.get_ident()
    seen_tids: list[int] = []
    orig_list = local.list_projects

    def spy_list(*args, **kwargs):
        seen_tids.append(threading.get_ident())
        return orig_list(*args, **kwargs)

    local.list_projects = spy_list  # type: ignore[method-assign]
    try:
        await ctrl.load_projects("local")
        assert seen_tids and seen_tids[0] != loop_tid
    finally:
        local.close()


@pytest.mark.asyncio
async def test_controller_detail_metadata_and_reorder_on_real_local_db(tmp_path: Path) -> None:
    local = LocalWritingService(tmp_path / "writing.sqlite")
    scope = WritingScopeService(local_service=local, server_service=None)
    ctrl = WritingController(scope)
    try:
        proj = await ctrl.create_project("local", title="Sea Chronicle", genre="Fiction")
        ms = await ctrl.create_child("local", {"kind": "project", "id": proj["id"]}, {"title": "Part I"})
        ch = await ctrl.create_child(
            "local",
            {"kind": "manuscript", "id": ms["id"], "project_id": proj["id"]},
            {"title": "Chapter 1"},
        )
        sc1 = await ctrl.create_child(
            "local",
            {"kind": "chapter", "id": ch["id"], "project_id": proj["id"]},
            {"title": "Scene A", "content_markdown": "Alpha"},
        )
        sc2 = await ctrl.create_child(
            "local",
            {"kind": "chapter", "id": ch["id"], "project_id": proj["id"]},
            {"title": "Scene B", "content_markdown": "Beta"},
        )

        assert (await ctrl.load_entity_detail("local", "project", proj["id"]))["title"] == "Sea Chronicle"
        assert (await ctrl.load_entity_detail("local", "manuscript", ms["id"]))["title"] == "Part I"
        assert (await ctrl.load_entity_detail("local", "chapter", ch["id"]))["title"] == "Chapter 1"
        assert (await ctrl.load_entity_detail("local", "scene", sc1["id"]))["title"] == "Scene A"

        updated_proj = await ctrl.save_metadata(
            "local",
            "project",
            proj["id"],
            {"subtitle": "A Tale", "target_word_count": 50000},
            expected_version=proj["version"],
        )
        assert updated_proj["subtitle"] == "A Tale"
        assert updated_proj["target_word_count"] == 50000
        assert updated_proj["version"] == proj["version"] + 1

        reordered = await ctrl.reorder_items(
            "local",
            proj["id"],
            "scenes",
            [
                {"id": sc2["id"], "sort_order": 1.0, "version": sc2["version"]},
                {"id": sc1["id"], "sort_order": 2.0, "version": sc1["version"]},
            ],
        )
        assert reordered is True
        structure = await ctrl.load_project_structure("local", proj["id"])
        scene_ids = [s["id"] for s in structure["manuscripts"][0]["chapters"][0]["scenes"]]
        assert scene_ids == [sc2["id"], sc1["id"]]
    finally:
        local.close()


@pytest.mark.asyncio
async def test_controller_filter_structure_nodes(tmp_path: Path) -> None:
    local = LocalWritingService(tmp_path / "writing.sqlite")
    scope = WritingScopeService(local_service=local, server_service=None)
    ctrl = WritingController(scope)
    try:
        proj = await ctrl.create_project("local", title="Atlas")
        ms = await ctrl.create_child("local", {"kind": "project", "id": proj["id"]}, {"title": "Book One"})
        ch = await ctrl.create_child(
            "local",
            {"kind": "manuscript", "id": ms["id"], "project_id": proj["id"]},
            {"title": "Stormfront"},
        )
        sc = await ctrl.create_child(
            "local",
            {"kind": "chapter", "id": ch["id"], "project_id": proj["id"]},
            {"title": "Lighthouse Watch", "synopsis": "Fog rolls in"},
        )
        loose_ch = await ctrl.create_child(
            "local",
            {"kind": "unassigned_chapters", "project_id": proj["id"]},
            {"title": "Epilogue Notes"},
        )
        structure = await ctrl.load_project_structure("local", proj["id"])

        assert ctrl.filter_structure_nodes(None, "anything") == []
        all_nodes = ctrl.filter_structure_nodes(structure, "")
        assert [n["id"] for n in all_nodes] == [ms["id"], ch["id"], sc["id"], loose_ch["id"]]

        matched = ctrl.filter_structure_nodes(structure, "lighthouse")
        assert len(matched) == 1
        assert matched[0]["id"] == sc["id"]
        assert matched[0]["kind"] == "scene"

        matched_synopsis = ctrl.filter_structure_nodes(structure, "fog")
        assert [n["id"] for n in matched_synopsis] == [sc["id"]]
    finally:
        local.close()


def test_scope_service_get_capability_reports_server_configuration_trash_and_versions(
    tmp_path: Path,
) -> None:
    local = LocalWritingService(tmp_path / "writing.sqlite")
    try:
        unconfigured = WritingScopeService(local_service=local, server_service=None)
        ctrl = WritingController(unconfigured)

        # Unconfigured server reports unsupported without raising
        server_cap = ctrl.get_capability("server", action="list", entity_kind="trash")
        assert server_cap.supported is False
        assert server_cap.reason == "Server writing service is not configured."

        # Local backend supports trash and versions
        assert ctrl.get_capability("local", action="list", entity_kind="trash").supported is True
        assert ctrl.get_capability("local", action="restore", entity_kind="trash").supported is True
        assert ctrl.get_capability("local", action="create", entity_kind="version").supported is True

        # Partial server service without trash or version methods
        partial_server = SimpleNamespace()
        partial_scope = WritingScopeService(local_service=local, server_service=partial_server)
        assert partial_scope.get_capability(mode="server", action="list", entity_kind="trash").supported is False
        assert partial_scope.get_capability(mode="server", action="list", entity_kind="trash").reason == REASON_TRASH_RESTORE
        assert partial_scope.get_capability(mode="server", action="restore", entity_kind="trash").supported is False
        assert partial_scope.get_capability(mode="server", action="restore", entity_kind="trash").reason == REASON_TRASH_RESTORE
        for action in ("create", "list", "restore"):
            cap = partial_scope.get_capability(mode="server", action=action, entity_kind="version")
            assert cap.supported is False
            assert cap.reason == REASON_VERSION_HISTORY
        assert partial_scope.get_capability(mode="server", action="reparent", entity_kind="scene").reason == REASON_SCENE_REPARENT
        assert (
            partial_scope.get_capability(
                mode="server", action="create", entity_kind="scene", parent_kind="manuscript"
            ).reason
            == REASON_DIRECT_MANUSCRIPT_SCENE
        )

        # Full server service exposing trash and version methods
        full_server = SimpleNamespace(
            list_trash=lambda **_: [],
            restore_trash=lambda *_, **__: {},
            create_version=lambda *_, **__: {},
            list_versions=lambda *_, **__: [],
            restore_version=lambda *_, **__: {},
        )
        full_scope = WritingScopeService(local_service=local, server_service=full_server)
        assert full_scope.get_capability(mode="server", action="list", entity_kind="trash").supported is True
        assert full_scope.get_capability(mode="server", action="restore", entity_kind="trash").supported is True
        for action in ("create", "list", "restore"):
            assert full_scope.get_capability(mode="server", action=action, entity_kind="version").supported is True
    finally:
        local.close()


@pytest.mark.asyncio
async def test_single_flight_saver_concurrent_flush_and_error_recovery(tmp_path: Path) -> None:
    local = LocalWritingService(tmp_path / "writing.sqlite")
    scope = WritingScopeService(local_service=local, server_service=None)
    ctrl = WritingController(scope)
    try:
        proj = await ctrl.create_project("local", title="Novel")
        ms = await ctrl.create_child("local", {"kind": "project", "id": proj["id"]}, {"title": "Book"})
        ch = await ctrl.create_child("local", {"kind": "manuscript", "id": ms["id"], "project_id": proj["id"]}, {"title": "Ch1"})
        sc = await ctrl.create_child("local", {"kind": "chapter", "id": ch["id"], "project_id": proj["id"]}, {"title": "S1", "content_markdown": "v0"})

        saver = SingleFlightSceneSaver(ctrl)
        # Error recovery: version conflict should not wedge saver
        with pytest.raises(ValueError, match="version conflict"):
            await saver.flush("local", sc["id"], lambda: "bad", expected_version=999)

        # Subsequent flush succeeds cleanly
        buffer = {"text": "first"}
        started = asyncio.Event()
        release = asyncio.Event()
        orig_save = ctrl.save_scene

        async def slow_first(source, scene_id, content_markdown, *, expected_version=None):
            if content_markdown == "first":
                started.set()
                await release.wait()
            return await orig_save(source, scene_id, content_markdown, expected_version=expected_version)

        ctrl.save_scene = slow_first  # type: ignore[method-assign]
        t1 = asyncio.create_task(
            saver.flush("local", sc["id"], lambda: buffer["text"], expected_version=sc["version"])
        )
        await started.wait()
        # Unrelated scene dirty mark does not affect active scene
        saver.mark_dirty("other-scene-id")
        buffer["text"] = "second"
        # Concurrent second flush joins the in-flight save and schedules re-save
        t2 = asyncio.create_task(
            saver.flush("local", sc["id"], lambda: buffer["text"], expected_version=sc["version"])
        )
        await asyncio.sleep(0)
        release.set()
        res1, res2 = await asyncio.gather(t1, t2)
        assert res1 is not None and res2 is not None
        assert res1["content_markdown"] == "second"
        assert res2["content_markdown"] == "second"
        assert res1["version"] == sc["version"] + 2
    finally:
        local.close()
