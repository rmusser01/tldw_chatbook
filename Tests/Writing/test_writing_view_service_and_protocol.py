"""Tests for app-free WritingViewService and strict v3 writing.* protocol (TASK-51274)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    ControlProtocolError,
)
from tldw_chatbook.Writing_Interop.local_writing_service import LocalWritingService
from tldw_chatbook.Writing_Interop.protocol import (
    MAX_WRITING_BODY_BYTES,
    MAX_WRITING_QUERY_BYTES,
    WRITING_PROTOCOL_SCHEMA_VERSION,
    WritingChangedEvent,
    WritingCommandRequest,
    WritingCommandResponse,
    WritingProtocolHostHandler,
    WritingSnapshotRequest,
    WritingSnapshotResponse,
)
from tldw_chatbook.Writing_Interop.writing_scope_service import WritingScopeService
from tldw_chatbook.Writing_Interop.writing_view_service import (
    WritingChangeNotification,
    WritingServiceClosedError,
    WritingViewService,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "Tests" / "fixtures" / "protocol" / "writing"


def _make_service(
    *, server_service: Any = None, server_configured: bool = False
) -> WritingViewService:
    local = LocalWritingService(":memory:")
    scope = WritingScopeService(
        local_service=local,
        server_service=server_service,
    )
    return WritingViewService(
        scope,
        server_configured=server_configured,
        owns_service=True,
    )


class _FakeServerWritingService:
    """Minimal async server backend double exercising backend switch & capability gating."""

    def __init__(self) -> None:
        self._projects = [
            {
                "id": "srv-proj-1",
                "title": "Server Novel",
                "status": "writing",
                "word_count": 4,
                "target_word_count": 50000,
                "version": 1,
            }
        ]
        self._scenes = {
            "srv-sc-1": {
                "id": "srv-sc-1",
                "project_id": "srv-proj-1",
                "chapter_id": "srv-ch-1",
                "manuscript_id": None,
                "title": "Remote Beat",
                "status": "draft",
                "content_markdown": "Four remote prose words.",
                "word_count": 4,
                "version": 1,
            }
        }

    async def list_projects(self, **_kwargs: Any) -> list[dict[str, Any]]:
        return list(self._projects)

    async def get_structure(self, project_id: str) -> dict[str, Any]:
        return {
            "project_id": project_id,
            "manuscripts": [
                {
                    "id": "srv-ms-1",
                    "project_id": project_id,
                    "title": "Act I",
                    "status": "draft",
                    "word_count": 4,
                    "version": 1,
                    "scenes": [],
                    "chapters": [
                        {
                            "id": "srv-ch-1",
                            "project_id": project_id,
                            "manuscript_id": "srv-ms-1",
                            "title": "Chapter 1",
                            "status": "draft",
                            "word_count": 4,
                            "version": 1,
                            "scenes": [self._scenes["srv-sc-1"]],
                        }
                    ],
                }
            ],
            "unassigned_chapters": [],
        }

    async def get_scene(self, scene_id: str) -> dict[str, Any] | None:
        return self._scenes.get(scene_id)

    async def list_versions(self, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    async def list_trash(self, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    async def list_characters(self, _project_id: str) -> list[dict[str, Any]]:
        return []


def test_writing_view_service_and_protocol_have_zero_textual_or_app_imports() -> None:
    """ADR-250 / ADR-385 Rule 1: host service & protocol never import Textual or app."""
    for rel in (
        "tldw_chatbook/Writing_Interop/writing_view_service.py",
        "tldw_chatbook/Writing_Interop/protocol.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("textual")
                    assert not alias.name.startswith("tldw_chatbook.UI")
                    assert alias.name != "tldw_chatbook.app"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("textual")
                assert not node.module.startswith("tldw_chatbook.UI")
                assert node.module != "tldw_chatbook.app"


@pytest.mark.asyncio
async def test_writing_view_service_full_lifecycle_crud_versions_trash_and_story_bible() -> None:
    """End-to-end local SQLite lifecycle: project -> manuscript -> chapter -> scene -> save -> version -> trash -> bible."""
    svc = _make_service()
    events: list[WritingChangeNotification] = []
    unsub = svc.subscribe(events.append)
    try:
        snap0 = await svc.get_snapshot()
        assert snap0.revision == 1
        assert snap0.backend == "local"
        assert snap0.mode == "workbench"
        assert snap0.section == "outline"
        assert snap0.projects == ()

        # Create project -> manuscript -> chapter -> scene
        res_p = await svc.execute_command(
            "create_project",
            title="The Glass Meridian",
            subtitle="Book One",
            author="A. Vance",
            genre="Speculative",
            target_word_count=80_000,
        )
        assert res_p.accepted and res_p.snapshot is not None
        proj_id = res_p.snapshot.selected_project_id
        assert proj_id

        res_m = await svc.execute_command("create_manuscript", title="Part I")
        assert res_m.accepted and res_m.snapshot is not None
        ms_id = next(
            r.entity_id for r in res_m.snapshot.outline if r.kind == "manuscript"
        )

        res_c = await svc.execute_command(
            "create_chapter", title="Chapter 1", manuscript_id=ms_id
        )
        assert res_c.accepted and res_c.snapshot is not None
        ch_id = next(r.entity_id for r in res_c.snapshot.outline if r.kind == "chapter")

        res_s = await svc.execute_command(
            "create_scene",
            title="Opening Watch",
            chapter_id=ch_id,
            body_markdown="Salt clung to the brass lantern.",
        )
        assert res_s.accepted and res_s.snapshot is not None
        sc = res_s.snapshot.active_scene
        assert sc is not None
        assert sc.title == "Opening Watch"
        assert sc.word_count == 6
        assert sc.version == 1

        # Save scene with matching expected_version succeeds; stale expected_version fails cleanly
        res_save = await svc.execute_command(
            "save_scene",
            scene_id=sc.scene_id,
            body_markdown="Salt clung to the brass lantern as the harbor bells tolled.",
            synopsis="Foghorn wakes the watchtower.",
            status="revising",
            expected_version=1,
        )
        assert res_save.accepted and res_save.snapshot is not None
        assert res_save.snapshot.active_scene is not None
        assert res_save.snapshot.active_scene.version == 2
        assert res_save.snapshot.active_scene.status == "revising"
        assert res_save.snapshot.active_scene.word_count == 11

        res_stale = await svc.execute_command(
            "save_scene",
            scene_id=sc.scene_id,
            body_markdown="Stale overwrite",
            expected_version=1,
        )
        assert not res_stale.accepted
        assert res_stale.reason is not None

        # Create version snapshot, modify scene, then restore version
        res_v = await svc.execute_command("create_version", label="Harbor bells beat")
        assert res_v.accepted and res_v.snapshot is not None
        assert len(res_v.snapshot.versions) == 1
        assert res_v.snapshot.versions[0].word_count == 11
        vnum = res_v.snapshot.versions[0].version_number

        res_edit2 = await svc.execute_command(
            "save_scene",
            body_markdown="Temporary detour paragraph.",
            expected_version=2,
        )
        assert res_edit2.accepted and res_edit2.snapshot is not None
        assert res_edit2.snapshot.active_scene is not None
        assert "detour" in res_edit2.snapshot.active_scene.body_markdown

        res_restore_v = await svc.execute_command(
            "restore_version",
            version_number=vnum,
            expected_version=res_edit2.snapshot.active_scene.version,
        )
        assert res_restore_v.accepted and res_restore_v.snapshot is not None
        assert res_restore_v.snapshot.active_scene is not None
        assert "brass lantern" in res_restore_v.snapshot.active_scene.body_markdown

        # Quiet mode toggle + rename + Story Bible CRUD
        res_mode = await svc.execute_command("set_mode", mode="quiet")
        assert res_mode.accepted and res_mode.snapshot is not None
        assert res_mode.snapshot.mode == "quiet"

        res_rename = await svc.execute_command(
            "rename_entity",
            entity_kind="scene",
            entity_id=sc.scene_id,
            title="Opening Watch (Revised)",
        )
        assert res_rename.accepted and res_rename.snapshot is not None
        assert res_rename.snapshot.active_scene is not None
        assert res_rename.snapshot.active_scene.title == "Opening Watch (Revised)"

        res_sec = await svc.execute_command("set_section", section="story_bible")
        assert res_sec.accepted
        for bkind, bname in (
            ("character", "Capt. Mara Kestrel"),
            ("world_info", "North Breakwater"),
            ("plot_line", "The Missing Beacon"),
            ("plot_hole", "Tide timing mismatch"),
        ):
            res_b = await svc.execute_command(
                "create_bible_entry",
                bible_kind=bkind,
                name=bname,
                summary=f"Summary for {bname}",
            )
            assert res_b.accepted and res_b.snapshot is not None
            assert any(e.name == bname for e in res_b.snapshot.bible_entries)
            created_id = res_b.snapshot.selected_bible_id
            res_del_b = await svc.execute_command(
                "delete_bible_entry", bible_kind=bkind, entry_id=created_id
            )
            assert res_del_b.accepted and res_del_b.snapshot is not None
            assert all(e.entry_id != created_id for e in res_del_b.snapshot.bible_entries)

        # Delete scene -> appears in Trash -> restore_trash brings it back
        res_del_sc = await svc.execute_command(
            "delete_entity", entity_kind="scene", entity_id=sc.scene_id
        )
        assert res_del_sc.accepted and res_del_sc.snapshot is not None
        assert any(t.entity_id == sc.scene_id for t in res_del_sc.snapshot.trash)

        res_rest_t = await svc.execute_command(
            "restore_trash", entity_kind="scene", entity_id=sc.scene_id
        )
        assert res_rest_t.accepted and res_rest_t.snapshot is not None
        assert any(
            r.kind == "scene" and r.entity_id == sc.scene_id
            for r in res_rest_t.snapshot.outline
        )

        # Monotonic revisions & subscriber notifications
        assert len(events) >= 10
        revs = [e.revision for e in events]
        assert revs == sorted(revs) and len(set(revs)) == len(revs)
    finally:
        unsub()
        await svc.aclose()


@pytest.mark.asyncio
async def test_writing_view_service_server_switch_capability_gating_sanitization_and_close() -> None:
    """Backend switching enforces capability gates, sanitizes internal SQL/path errors, and refuses post-close calls."""
    fake_server = _FakeServerWritingService()
    svc = _make_service(server_service=fake_server, server_configured=True)
    handler = WritingProtocolHostHandler(svc)
    try:
        snap_msg = await handler.handle_message_async(
            WritingSnapshotRequest(refresh=True).to_control_message("req-1")
        )
        snap_resp = WritingSnapshotResponse.from_control_message(snap_msg)
        assert snap_resp.schema_version == WRITING_PROTOCOL_SCHEMA_VERSION
        assert snap_resp.snapshot.capabilities.can_switch_backend is True

        # Switch to server backend via protocol handler
        cmd_msg = await handler.handle_message_async(
            WritingCommandRequest(
                action="switch_backend", backend="server"
            ).to_control_message("req-2")
        )
        cmd_resp = WritingCommandResponse.from_control_message(cmd_msg)
        assert cmd_resp.accepted is True
        assert cmd_resp.snapshot is not None
        assert cmd_resp.snapshot.snapshot.backend == "server"
        assert cmd_resp.snapshot.snapshot.capabilities.supports_direct_manuscript_scenes is False
        assert cmd_resp.snapshot.snapshot.active_scene is not None
        assert cmd_resp.snapshot.snapshot.active_scene.title == "Remote Beat"

        # Direct manuscript scene creation is gated in server mode
        gated = await svc.execute_command(
            "create_scene", title="Direct", manuscript_id="srv-ms-1"
        )
        assert not gated.accepted
        assert gated.reason is not None and "unsupported in server mode" in gated.reason

        # Internal SQL/path exceptions are sanitized out of command responses
        async def _sql_boom(**_kwargs: Any) -> Any:
            raise RuntimeError(
                "sqlite3.OperationalError: SELECT * FROM writing_projects in /Users/dev/secret.db"
            )

        svc._scope.create_project = _sql_boom  # type: ignore[method-assign]
        res_err = await svc.execute_command("create_project", title="Boom")
        assert not res_err.accepted
        assert res_err.reason == "Writing action 'create_project' failed."
        assert "SELECT" not in res_err.reason
        assert "/Users/" not in res_err.reason
    finally:
        await svc.aclose()

    # Post-close calls raise WritingServiceClosedError / authority_unavailable
    with pytest.raises(WritingServiceClosedError):
        await svc.get_snapshot()
    with pytest.raises(ControlProtocolError) as exc_info:
        await handler.handle_message_async(
            WritingSnapshotRequest().to_control_message("req-closed")
        )
    assert exc_info.value.code == "authority_unavailable"


def test_writing_protocol_golden_fixtures_roundtrip_and_negative_cases() -> None:
    """All 6 shared JSON fixtures roundtrip cleanly and every negative fixture is rejected."""
    snap_req_raw = json.loads(
        (FIXTURE_DIR / "writing_snapshot_request.json").read_text(encoding="utf-8")
    )
    snap_req = WritingSnapshotRequest.from_control_message(
        ControlMessage(
            snap_req_raw["version"],
            snap_req_raw["type"],
            snap_req_raw["request_id"],
            snap_req_raw["deadline_ms"],
            snap_req_raw["payload"],
        )
    )
    assert snap_req.refresh is True
    assert snap_req.to_payload() == snap_req_raw["payload"]

    snap_resp_raw = json.loads(
        (FIXTURE_DIR / "writing_snapshot_response.json").read_text(encoding="utf-8")
    )
    snap_resp = WritingSnapshotResponse.from_control_message(
        ControlMessage(
            snap_resp_raw["version"],
            snap_resp_raw["type"],
            snap_resp_raw["request_id"],
            snap_resp_raw["deadline_ms"],
            snap_resp_raw["payload"],
        )
    )
    assert snap_resp.to_payload() == snap_resp_raw["payload"]

    cmd_req_raw = json.loads(
        (FIXTURE_DIR / "writing_command_request.json").read_text(encoding="utf-8")
    )
    cmd_req = WritingCommandRequest.from_control_message(
        ControlMessage(
            cmd_req_raw["version"],
            cmd_req_raw["type"],
            cmd_req_raw["request_id"],
            cmd_req_raw["deadline_ms"],
            cmd_req_raw["payload"],
        )
    )
    assert cmd_req.to_payload() == cmd_req_raw["payload"]

    cmd_resp_raw = json.loads(
        (FIXTURE_DIR / "writing_command_response.json").read_text(encoding="utf-8")
    )
    cmd_resp = WritingCommandResponse.from_control_message(
        ControlMessage(
            cmd_resp_raw["version"],
            cmd_resp_raw["type"],
            cmd_resp_raw["request_id"],
            cmd_resp_raw["deadline_ms"],
            cmd_resp_raw["payload"],
        )
    )
    assert cmd_resp.to_payload() == cmd_resp_raw["payload"]

    changed_raw = json.loads(
        (FIXTURE_DIR / "writing_changed_event.json").read_text(encoding="utf-8")
    )
    changed = WritingChangedEvent.from_control_message(
        ControlMessage(
            changed_raw["version"],
            changed_raw["type"],
            changed_raw["request_id"],
            changed_raw["deadline_ms"],
            changed_raw["payload"],
        )
    )
    assert changed.to_payload() == changed_raw["payload"]

    # Negative fixtures
    invalid_cases = json.loads(
        (FIXTURE_DIR / "writing_invalid_messages.json").read_text(encoding="utf-8")
    )
    assert len(invalid_cases) >= 20
    parsers = {
        "writing.snapshot.request": WritingSnapshotRequest.from_control_message,
        "writing.snapshot.response": WritingSnapshotResponse.from_control_message,
        "writing.command.request": WritingCommandRequest.from_control_message,
        "writing.command.response": WritingCommandResponse.from_control_message,
        "writing.changed": WritingChangedEvent.from_control_message,
    }
    for case in invalid_cases:
        raw = case["message"]
        msg_type = raw["type"]
        with pytest.raises((ValueError, ControlProtocolError)):
            msg = ControlMessage(
                raw["version"],
                msg_type,
                raw["request_id"],
                raw["deadline_ms"],
                raw["payload"],
            )
            parsers[msg_type](msg)

    # Runtime byte-bound checks (UTF-8)
    with pytest.raises(ValueError, match="query"):
        WritingCommandRequest.from_payload(
            {"action": "set_filter", "query": "é" * (MAX_WRITING_QUERY_BYTES // 2 + 1)}
        )
    with pytest.raises(ValueError, match="body_markdown"):
        WritingCommandRequest.from_payload(
            {
                "action": "save_scene",
                "body_markdown": "a" * (MAX_WRITING_BODY_BYTES + 1),
            }
        )
    # capabilities.backend mismatch rejected
    bad_snap_payload = dict(snap_resp_raw["payload"])
    bad_caps = dict(bad_snap_payload["capabilities"])
    bad_caps["backend"] = "server"
    bad_snap_payload["capabilities"] = bad_caps
    with pytest.raises(ValueError, match="capabilities.backend"):
        WritingSnapshotResponse.from_payload(bad_snap_payload)
    # wrong schema_version rejected
    bad_schema = dict(snap_resp_raw["payload"])
    bad_schema["schema_version"] = 2
    with pytest.raises(ValueError, match="schema_version"):
        WritingSnapshotResponse.from_payload(bad_schema)
    assert CONTROL_PROTOCOL_VERSION == 3


@pytest.mark.asyncio
async def test_writing_r1_regressions_truncation_capabilities_sanitization_reconcile_and_lifecycle() -> None:
    """Covers Neon R1 C1-C2, I1-I7, M1-M5, and handler error mapping."""
    import sqlite3

    from tldw_chatbook.Writing_Interop.writing_view_service import (
        _sanitize_error,
        _truncate_utf8,
    )

    # C1: UTF-8 truncation with multi-byte ellipsis never exceeds max_bytes
    for limit in (0, 1, 2, 3, 4, 64, MAX_WRITING_QUERY_BYTES, MAX_WRITING_BODY_BYTES):
        out = _truncate_utf8("é" * (limit + 20), limit)
        assert len(out.encode("utf-8")) <= limit

    # I5: SQLite errors & secrets are sanitized; benign English 'select ... from ...' survives
    assert (
        _sanitize_error(
            sqlite3.OperationalError("no such table: writing_scenes"), fallback="safe"
        )
        == "safe"
    )
    assert (
        _sanitize_error(
            sqlite3.IntegrityError("UNIQUE constraint failed: writing_projects.id"),
            fallback="safe",
        )
        == "safe"
    )
    assert (
        _sanitize_error(
            RuntimeError("Authorization: Bearer secret-token-123"), fallback="safe"
        )
        == "safe"
    )
    assert (
        _sanitize_error(
            RuntimeError("File missing at /opt/app/private.db"), fallback="safe"
        )
        == "safe"
    )
    benign = _sanitize_error(
        ValueError("Please select a chapter from the outline."), fallback="safe"
    )
    assert benign == "Please select a chapter from the outline."

    # C2 & M2: Server without version/trash/bible callables exposes false capability flags & gates mutations
    class _MinimalServer:
        async def list_projects(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return [{"id": "sp1", "title": "Srv", "status": "draft", "version": 1}]

        async def get_structure(self, project_id: str) -> dict[str, Any]:
            return {"project_id": project_id, "manuscripts": [], "unassigned_chapters": []}

    minimal_svc = _make_service(server_service=_MinimalServer(), server_configured=True)
    try:
        sw = await minimal_svc.execute_command("switch_backend", backend="server")
        assert sw.accepted and sw.snapshot is not None
        caps = sw.snapshot.capabilities
        assert caps.supports_direct_manuscript_scenes is False
        assert caps.supports_versions is False
        assert caps.supports_trash_restore is False
        assert caps.supports_story_bible is False
        assert not (await minimal_svc.execute_command("create_version")).accepted
        assert not (await minimal_svc.execute_command("restore_trash", trash_id="scene:s1")).accepted
        assert not (await minimal_svc.execute_command("create_bible_entry", name="Hero")).accepted
    finally:
        await minimal_svc.aclose()

    # Local service: oversized prose truncation roundtrips through strict protocol,
    # filtered outline keeps selected_scene_id in sync, restore_trash uses explicit trash_id,
    # force_refresh bumps revision, bool expected_version is rejected, owns_service=False keeps DB open.
    local = LocalWritingService(":memory:")
    scope = WritingScopeService(local_service=local, server_service=None)
    svc = WritingViewService(scope, owns_service=False)
    handler = WritingProtocolHostHandler(svc)
    try:
        await svc.execute_command("create_project", title="Proj A")
        await svc.execute_command("create_manuscript", title="Part 1")
        # Direct manuscript scene in local mode + unassigned chapter
        r_direct = await svc.execute_command(
            "create_scene", title="Direct Scene \x1b[31mRed\x1b[0m", body_markdown="Direct\x00 prose"
        )
        assert r_direct.accepted and r_direct.snapshot is not None
        direct_id = r_direct.snapshot.selected_scene_id
        # Control chars stripped so protocol round-trip passes cleanly
        proto_snap = WritingSnapshotResponse.from_snapshot(r_direct.snapshot)
        assert WritingSnapshotResponse.from_payload(proto_snap.to_payload()) == proto_snap

        # Oversized body (> 65536 bytes) in local DB truncates cleanly <= 65536 UTF-8 bytes
        local.update_scene(direct_id, content_markdown="é" * 40_000)
        snap_big = await svc.get_snapshot(force_refresh=True)
        assert snap_big.revision > r_direct.revision
        assert snap_big.active_scene is not None
        assert len(snap_big.active_scene.body_markdown.encode("utf-8")) <= MAX_WRITING_BODY_BYTES
        WritingSnapshotResponse.from_payload(
            WritingSnapshotResponse.from_snapshot(snap_big).to_payload()
        )

        # Unassigned chapter + second scene + filter reconciliation + selection actions
        r_ch = await svc.execute_command("create_chapter", title="Ch 2", manuscript_id="")
        assert r_ch.accepted and r_ch.snapshot is not None
        ch_id = next(r.entity_id for r in r_ch.snapshot.outline if r.kind == "chapter")
        r_sc2 = await svc.execute_command("create_scene", title="Harbor Epilogue", chapter_id=ch_id)
        assert r_sc2.accepted and r_sc2.snapshot is not None
        sc2_id = r_sc2.snapshot.selected_scene_id

        # bool expected_version rejected cleanly (M3)
        r_bool_ev = await svc.execute_command(
            "set_scene_status", scene_id=sc2_id, status="complete", expected_version=True
        )
        assert not r_bool_ev.accepted
        assert r_bool_ev.reason is not None and "expected_version" in r_bool_ev.reason

        r_status = await svc.execute_command(
            "set_scene_status", scene_id=sc2_id, status="complete", expected_version=1
        )
        assert r_status.accepted and r_status.snapshot is not None
        assert r_status.snapshot.active_scene is not None
        assert r_status.snapshot.active_scene.status == "complete"

        # Filter hides sc2 -> active_scene reconciles to remaining visible scene (direct_id)
        r_filt = await svc.execute_command("set_filter", query="Direct", status_filter="draft")
        assert r_filt.accepted and r_filt.snapshot is not None
        assert r_filt.snapshot.selected_scene_id == direct_id
        assert r_filt.snapshot.active_scene is not None
        assert r_filt.snapshot.active_scene.scene_id == direct_id

        r_clr = await svc.execute_command("clear_filters")
        assert r_clr.accepted and r_clr.snapshot is not None
        assert r_clr.snapshot.filter_query == "" and r_clr.snapshot.status_filter == "all"

        # move_selection & select_outline_row
        r_mv = await svc.execute_command("move_selection", delta=1)
        assert r_mv.accepted
        r_sel = await svc.execute_command("select_outline_row", row_id=f"scene:{sc2_id}")
        assert r_sel.accepted and r_sel.snapshot is not None
        assert r_sel.snapshot.selected_scene_id == sc2_id

        # Delete both scenes -> restore_trash with explicit trash_id restores ONLY the requested one (I4)
        await svc.execute_command("delete_entity", entity_kind="scene", entity_id=direct_id)
        await svc.execute_command("delete_entity", entity_kind="scene", entity_id=sc2_id)
        r_bad_tid = await svc.execute_command("restore_trash", trash_id="bogus")
        assert not r_bad_tid.accepted
        r_sel_t = await svc.execute_command("select_trash", trash_id=f"scene:{sc2_id}")
        assert r_sel_t.accepted
        r_rest = await svc.execute_command("restore_trash", trash_id=f"scene:{direct_id}")
        assert r_rest.accepted and r_rest.snapshot is not None
        outline_scene_ids = {r.entity_id for r in r_rest.snapshot.outline if r.kind == "scene"}
        assert direct_id in outline_scene_ids and sc2_id not in outline_scene_ids

        # apply_nav_context clears stale selection when switching projects (I7)
        r_p2 = await svc.execute_command("create_project", title="Proj B")
        assert r_p2.accepted and r_p2.snapshot is not None
        proj_b_id = r_p2.snapshot.selected_project_id
        proj_a_id = next(p.project_id for p in r_p2.snapshot.projects if p.title == "Proj A")
        r_nav = await svc.execute_command(
            "apply_nav_context", project_id=proj_a_id, section="versions", mode="quiet"
        )
        assert r_nav.accepted and r_nav.snapshot is not None
        assert r_nav.snapshot.selected_project_id == proj_a_id
        assert r_nav.snapshot.mode == "quiet" and r_nav.snapshot.section == "versions"
        assert (await svc.execute_command("select_project", project_id=proj_b_id)).accepted

        # Handler error mapping: unsupported_version, unknown_message_type, invalid_payload
        with pytest.raises(ControlProtocolError) as e_ver:
            await handler.handle_message_async(
                ControlMessage(2, "writing.snapshot.request", "r1", None, {})
            )
        assert e_ver.value.code == "unsupported_version"

        with pytest.raises(ControlProtocolError) as e_unk:
            await handler.handle_message_async(
                ControlMessage(CONTROL_PROTOCOL_VERSION, "health.request", "r2", None, {})
            )
        assert e_unk.value.code == "unknown_message_type"

        with pytest.raises(ControlProtocolError) as e_bad:
            await handler.handle_message_async(
                ControlMessage(
                    CONTROL_PROTOCOL_VERSION,
                    "writing.command.request",
                    "r3",
                    None,
                    {"action": "set_section"},
                )
            )
        assert e_bad.value.code == "invalid_payload"
    finally:
        # Idempotent double aclose() with owns_service=False leaves local DB usable
        await svc.aclose()
        await svc.aclose()
        assert len(local.list_projects()) == 2
        local.close()
