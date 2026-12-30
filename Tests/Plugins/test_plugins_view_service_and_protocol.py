"""Tests for app-free PluginsViewService and v3 plugins.* protocol (TASK-51262)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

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
from tldw_chatbook.Plugins.plugins_view_service import (
    PLUGINS_METADATA_UNAVAILABLE_STATUS,
    PluginsViewService,
    display_text,
)
from tldw_chatbook.Plugins.protocol import (
    MAX_PLUGINS_ID_CHARS,
    MAX_PLUGINS_PAGE,
    MAX_PLUGINS_QUERY_CHARS,
    PLUGINS_PROTOCOL_SCHEMA_VERSION,
    PluginsChangedEvent,
    PluginsCommandRequest,
    PluginsCommandResponse,
    PluginsProtocolHandler,
    PluginsSnapshotRequest,
    PluginsSnapshotResponse,
    build_plugins_protocol_fixtures,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "Tests" / "fixtures" / "protocol" / "plugins"


def _sample_installed(installation_id: str = "inst-review-001", alias: str = "Review Helper"):
    return SimpleNamespace(
        installation_id=installation_id,
        alias=alias,
        effective_active=True,
        override="workspace enabled",
        activation_default=True,
        trusted=True,
        selected_components=("skill.review",),
        ready_components=("skill.review",),
        revision_digest="sha256:rev001",
        dialect="chatbook-native",
        source_id="src-official",
        origin="https://plugins.example.test/review.git",
        ref="v1.0.0",
        commit="deadbeef",
        components=(
            SimpleNamespace(
                component_id="skill.review",
                support="supported",
                evidence=(),
                dependencies=(),
                blockers=(),
            ),
        ),
    )


def _sample_source(source_id: str = "src-official", *, stale: bool = False):
    return SimpleNamespace(
        source_id=source_id,
        locator=SimpleNamespace(url="https://plugins.example.test/catalog.git", ref="main"),
        catalog_path=".agents/plugins/marketplace.json",
        fetched_at="2026-12-30T08:00:00+00:00",
        cached=True,
        refresh_error="network offline" if stale else None,
    )


def _sample_entry(identity: str = "entry-1", source_id: str = "src-official"):
    return SimpleNamespace(
        name="Remote Skill",
        source_id=source_id,
        identity=identity,
        support="supported",
        local_path=None,
        package_locator="https://plugins.example.test/skill.git",
        digest="sha256:entry001",
        diagnostics=(),
    )


def test_plugins_view_service_and_protocol_have_zero_ui_or_textual_imports():
    forbidden_prefixes = (
        "textual",
        "rich",
        "tldw_chatbook.UI",
        "tldw_chatbook.Widgets",
        "tldw_chatbook.app",
    )
    for rel in (
        "tldw_chatbook/Plugins/plugins_view_service.py",
        "tldw_chatbook/Plugins/protocol.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert not any(
                    name == prefix or name.startswith(prefix + ".")
                    for prefix in forbidden_prefixes
                ), f"{rel} imported forbidden module {name!r}"


@pytest.mark.asyncio
async def test_plugins_view_service_views_search_selection_refresh_and_readme():
    workspace = ["workspace-a", "Workspace Alpha"]
    refreshed: list[str] = []
    installed_rows = [_sample_installed("inst-1", "Alpha Review"), _sample_installed("inst-2", "Beta Lint")]
    sources = [_sample_source("src-official", stale=True)]
    entries = [_sample_entry("entry-1", "src-official")]

    async def _read_installed(_ws, query, offset, limit):
        matched = [r for r in installed_rows if query.casefold() in r.alias.casefold()]
        return matched[offset : offset + limit]

    async def _refresh_source(source_id: str) -> None:
        refreshed.append(source_id)
        sources[0].refresh_error = None

    async def _read_readme(inst_id: str, rev: str, _ws: str | None) -> str:
        return f"README for {inst_id} ({rev}) \x1b[31mRED\x1b[0m"

    svc = PluginsViewService(
        read_active_workspace=lambda: (workspace[0], workspace[1]),
        read_installed=_read_installed,
        load_cached=lambda: None,
        search_entries=lambda q, off, lim: [e for e in entries if q.casefold() in e.name.casefold()][off : off + lim],
        list_sources=lambda: tuple(sources),
        refresh_source=_refresh_source,
        read_readme=_read_readme,
        read_authority_status=lambda: "ready",
        page_size=1,
    )

    snap1 = await svc.snapshot()
    assert snap1.revision == 1
    assert snap1.view == "installed"
    assert snap1.has_next is True
    assert snap1.has_previous is False
    assert snap1.scope_line == "Activation in: Workspace Alpha | Installation: this device"
    assert len(snap1.rows) == 1
    assert snap1.rows[0].item_id == "inst-1"

    # Pagination to page 1.
    page_res = await svc.set_page(1)
    assert page_res.accepted
    assert page_res.snapshot.has_previous is True
    assert page_res.snapshot.has_next is False
    assert page_res.snapshot.rows[0].item_id == "inst-2"

    # Search resets page to 0.
    query_res = await svc.set_query("Alpha")
    assert query_res.accepted
    assert query_res.snapshot.page == 0
    assert [r.item_id for r in query_res.snapshot.rows] == ["inst-1"]

    # Select item + read README (ANSI sanitized).
    sel_res = await svc.select_item("inst-1")
    assert sel_res.accepted
    assert sel_res.snapshot.selected_item_id == "inst-1"
    assert "Alpha Review" in sel_res.snapshot.detail_text

    readme_res = await svc.read_selected_readme()
    assert readme_res.accepted
    assert "README · untrusted literal text" in readme_res.snapshot.readme_text
    assert "\x1b" not in readme_res.snapshot.readme_text
    assert "README for inst-1" in readme_res.snapshot.readme_text

    # Clear search, switch to marketplaces (stale cache banner), and refresh source.
    await svc.set_query("")
    mkt_res = await svc.set_view("marketplaces")
    assert mkt_res.accepted
    assert mkt_res.snapshot.stale_cache is True
    assert "stale cached" in mkt_res.snapshot.status_line
    sel_src = await svc.select_item("src-official")
    assert sel_src.accepted
    ref_res = await svc.refresh_selected_source()
    assert ref_res.accepted
    assert refreshed == ["src-official"]
    assert ref_res.snapshot.stale_cache is False

    # Switch to browse view.
    browse_res = await svc.set_view("browse")
    assert browse_res.accepted
    assert [r.item_id for r in browse_res.snapshot.rows] == ["entry-1"]


@pytest.mark.asyncio
async def test_plugins_view_service_refuses_stale_readme_when_workspace_changes_midflight():
    ws_box = ["workspace-a", "A"]
    installed = [_sample_installed("inst-1", "Review")]

    async def _read_readme(_inst_id, _rev, _ws):
        # Workspace switches while README I/O is in flight.
        ws_box[0] = "workspace-b"
        ws_box[1] = "B"
        return "OLD WORKSPACE SECRET README"

    svc = PluginsViewService(
        read_active_workspace=lambda: (ws_box[0], ws_box[1]),
        read_installed=lambda _ws, _q, _o, _l: installed,
        read_readme=_read_readme,
        read_authority_status=lambda: "ready",
    )
    await svc.snapshot()
    await svc.select_item("inst-1")
    res = await svc.read_selected_readme()
    assert not res.accepted
    assert res.reason == "workspace_changed"
    assert res.snapshot.workspace_id == "workspace-b"
    assert "OLD WORKSPACE SECRET README" not in res.snapshot.readme_text
    assert res.snapshot.readme_text == ""


@pytest.mark.asyncio
async def test_plugins_view_service_handles_metadata_unavailable_cleanly():
    def _boom(_ws, _q, _o, _l):
        raise PermissionError("locked")

    svc = PluginsViewService(
        read_active_workspace=lambda: (None, "Global default"),
        read_installed=_boom,
        read_authority_status=lambda: "locked",
    )
    snap = await svc.snapshot()
    assert snap.status_line == PLUGINS_METADATA_UNAVAILABLE_STATUS
    assert snap.authority_status == "locked"
    assert snap.rows == ()
    assert display_text("[b]x\x1b[31m", limit=32) == "[b]x"


def test_committed_plugins_golden_fixtures_match_exporter_and_roundtrip():
    generated = build_plugins_protocol_fixtures()
    assert len(generated) == 6
    for filename, expected_bytes in generated.items():
        path = FIXTURES_DIR / filename
        assert path.exists(), f"missing fixture {path}"
        committed = path.read_bytes()
        assert committed == expected_bytes, f"fixture drift in {filename}"
        msg = decode_control_frame(committed)
        assert msg.version == CONTROL_PROTOCOL_VERSION
        # Re-encode and decode round-trip.
        wire = encode_control_frame(msg)
        assert decode_control_frame(wire[4:]) == msg

    snap_req = PluginsSnapshotRequest.from_control_message(
        decode_control_frame((FIXTURES_DIR / "plugins_snapshot_request.json").read_bytes())
    )
    assert snap_req.refresh is True

    snap_resp = PluginsSnapshotResponse.from_control_message(
        decode_control_frame((FIXTURES_DIR / "plugins_snapshot_response.json").read_bytes())
    )
    assert snap_resp.schema_version == PLUGINS_PROTOCOL_SCHEMA_VERSION
    assert snap_resp.plugin_rows[0].item_id == "inst-review-001"

    cmd_req = PluginsCommandRequest.from_control_message(
        decode_control_frame((FIXTURES_DIR / "plugins_command_request.json").read_bytes())
    )
    assert cmd_req.action == "select_item"

    cmd_resp = PluginsCommandResponse.from_control_message(
        decode_control_frame((FIXTURES_DIR / "plugins_command_response.json").read_bytes())
    )
    assert cmd_resp.accepted is True

    readme_resp = PluginsCommandResponse.from_control_message(
        decode_control_frame((FIXTURES_DIR / "plugins_command_readme_response.json").read_bytes())
    )
    assert readme_resp.snapshot is not None
    assert "Checks diffs" in readme_resp.snapshot.readme_text

    changed = PluginsChangedEvent.from_control_message(
        decode_control_frame((FIXTURES_DIR / "plugins_changed.json").read_bytes())
    )
    assert changed.revision == 3


def test_plugins_protocol_rejects_invalid_inputs_with_exact_codes():
    with pytest.raises(ControlProtocolError) as exc:
        PluginsCommandRequest(action="bogus").validate()
    assert exc.value.code == "invalid_plugins_action"

    with pytest.raises(ControlProtocolError) as exc:
        PluginsCommandRequest(action="set_view", view="unknown").validate()
    assert exc.value.code == "invalid_plugins_view"

    with pytest.raises(ControlProtocolError) as exc:
        PluginsCommandRequest(action="set_query", query="x" * (MAX_PLUGINS_QUERY_CHARS + 1)).validate()
    assert exc.value.code == "invalid_plugins_query"

    with pytest.raises(ControlProtocolError) as exc:
        PluginsCommandRequest(action="set_page", page=MAX_PLUGINS_PAGE + 1).validate()
    assert exc.value.code == "invalid_payload_field"

    with pytest.raises(ControlProtocolError) as exc:
        PluginsCommandRequest(action="select_item", item_id="a" * (MAX_PLUGINS_ID_CHARS + 1)).validate()
    assert exc.value.code == "invalid_plugins_item_id"

    with pytest.raises(ControlProtocolError) as exc:
        PluginsCommandRequest(action="refresh", view="installed").validate()
    assert exc.value.code == "unknown_payload_field"


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_plugins_protocol_handler_and_control_client_changed_event_loopback():
    installed = [_sample_installed("inst-1", "Review")]
    svc = PluginsViewService(
        read_active_workspace=lambda: ("ws-1", "WS One"),
        read_installed=lambda _ws, _q, _o, _l: installed,
        read_authority_status=lambda: "ready",
    )
    handler = PluginsProtocolHandler(svc)

    snapshot_id = "a" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("plugins-child")
    client = CanvasControlClient(
        launch.environment,
        runtime_snapshot_id=snapshot_id,
        handler=handler.handle_message_async,
    )
    try:
        await client.start()
        await broker.wait_connected("plugins-child", timeout=5.0)
        snap_reply = await broker.request(
            "plugins-child",
            "plugins.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = PluginsSnapshotResponse.from_control_message(snap_reply)
        assert snap.revision == 1
        assert snap.plugin_rows[0].item_id == "inst-1"

        cmd_reply = await broker.request(
            "plugins-child",
            "plugins.command.request",
            {"action": "select_item", "item_id": "inst-1"},
            timeout=5.0,
        )
        cmd = PluginsCommandResponse.from_control_message(cmd_reply)
        assert cmd.accepted is True
        assert cmd.snapshot is not None
        assert cmd.snapshot.selected_item_id == "inst-1"

        # Push coalescable plugins.changed burst (rev 1 then rev 2) and verify coalescing on broker.
        first_evt = dict(handler.changed_event_from_snapshot(await svc.snapshot()), revision=1)
        second_evt = handler.changed_event_from_snapshot(await svc.snapshot())
        await client.send_plugins_changed_event(first_evt)
        await client.send_plugins_changed_event(second_evt)
        # FIFO request barrier ensures both push frames have been queued/coalesced on the broker.
        barrier = await broker.request(
            "plugins-child", "plugins.snapshot.request", {}, timeout=5.0
        )
        assert barrier.message_type == "plugins.snapshot.response"

        evt_msg = await broker.next_event("plugins-child", timeout=2.0)
        assert evt_msg.message_type == "plugins.changed"
        evt = PluginsChangedEvent.from_control_message(evt_msg)
        assert evt.revision == cmd.revision
        assert evt.workspace_id == "ws-1"
    finally:
        await client.aclose()
        await broker.aclose()


@pytest.mark.asyncio
async def test_from_source_service_keyword_only_search_and_refresh_error():
    """Verify from_source_service wraps keyword-only SourceService.search & surfaces refresh_error."""
    installed = [_sample_installed("inst-kw-1", "KW Review")]
    entries = [_sample_entry("entry-kw-1", "src-kw")]
    sources = [_sample_source("src-kw", stale=True)]

    class FakePluginService:
        async def management_snapshot(self, workspace_id, *, query="", offset=0, limit=50):
            return installed[offset : offset + limit]

        async def management_readme(self, installation_id, revision_digest, *, workspace_id=None):
            return f"kw-readme:{installation_id}:{revision_digest}:{workspace_id}"

        async def authority_status(self):
            return "ready"

    class FakeSourceService:
        plugins = FakePluginService()

        async def load_cached(self):
            return None

        # Exact keyword-only signature matching real SourceService.search!
        def search(self, query: str, *, offset: int, limit: int = 50):
            return entries[offset : offset + limit]

        def list_sources(self):
            return tuple(sources)

        async def refresh(self, source_id: str):
            return SimpleNamespace(source_id=source_id, refresh_error="catalog_refresh_failed")

    svc = PluginsViewService.from_source_service(
        FakeSourceService(),
        read_active_workspace=lambda: ("ws-kw", "Workspace KW"),
    )
    snap_inst = await svc.snapshot()
    assert [r.item_id for r in snap_inst.rows] == ["inst-kw-1"]
    assert (await svc.select_item("inst-kw-1")).accepted
    readme = await svc.read_selected_readme()
    assert readme.accepted and "kw-readme:inst-kw-1" in readme.snapshot.readme_text

    browse = await svc.set_view("browse")
    assert browse.accepted
    assert [r.item_id for r in browse.snapshot.rows] == ["entry-kw-1"]

    mkt = await svc.set_view("marketplaces")
    assert mkt.accepted
    assert (await svc.select_item("src-kw")).accepted
    ref = await svc.refresh_selected_source()
    assert not ref.accepted
    assert ref.status == "error"
    assert ref.reason == "source_refresh_failed"
    assert "catalog_refresh_failed" in ref.message


@pytest.mark.asyncio
async def test_preflight_stale_workspace_and_midflight_refresh_refusal():
    ws_box = ["ws-a", "A"]
    installed = [_sample_installed("inst-1", "Review")]
    sources = [_sample_source("src-1")]
    read_calls: list[str] = []

    async def _read_readme(inst_id, _rev, _ws):
        read_calls.append(inst_id)
        return "SHOULD NEVER RUN"

    async def _refresh_source(_src_id):
        # Workspace shifts mid-flight during refresh.
        ws_box[0] = "ws-c"
        ws_box[1] = "C"
        return SimpleNamespace(refresh_error=None)

    svc = PluginsViewService(
        read_active_workspace=lambda: (ws_box[0], ws_box[1]),
        read_installed=lambda _ws, _q, _o, _l: installed,
        list_sources=lambda: tuple(sources),
        refresh_source=_refresh_source,
        read_readme=_read_readme,
        read_authority_status=lambda: "ready",
    )
    await svc.snapshot()
    await svc.select_item("inst-1")
    # Workspace changes BEFORE calling read_selected_readme -> pre-flight refusal without I/O.
    ws_box[0], ws_box[1] = "ws-b", "B"
    res_readme = await svc.read_selected_readme()
    assert not res_readme.accepted
    assert res_readme.reason == "workspace_changed"
    assert read_calls == []
    assert res_readme.snapshot.workspace_id == "ws-b"

    # Stay in installed view and call refresh_selected_source("src-1"): mid-flight workspace
    # shift must refuse WITHOUT hijacking view away from "installed".
    res_refresh = await svc.refresh_selected_source("src-1")
    assert not res_refresh.accepted
    assert res_refresh.reason == "workspace_changed"
    assert res_refresh.snapshot.view == "installed"
    assert res_refresh.snapshot.workspace_id == "ws-c"


@pytest.mark.asyncio
async def test_protocol_handler_roundtrips_hashed_long_and_control_char_ids_and_dedups():
    long_id = "inst-" + ("x" * (MAX_PLUGINS_ID_CHARS + 20))
    ctrl_id = "inst\x1b[31m-ctrl"
    installed = [
        _sample_installed(long_id, "Long Plugin"),
        _sample_installed(ctrl_id, "Ctrl Plugin"),
        _sample_installed("", "Empty One"),
        _sample_installed("", "Empty Two"),
    ]
    svc = PluginsViewService(
        read_active_workspace=lambda: ("ws-1", "WS"),
        read_installed=lambda _ws, _q, _o, _l: installed,
        read_readme=lambda iid, _rev, _ws: f"readme-for:{iid}",
        read_authority_status=lambda: "ready",
    )
    handler = PluginsProtocolHandler(svc)
    snap_msg = await handler.handle_message_async(
        PluginsSnapshotRequest(refresh=True).to_control_message("s-1", 1_900_000_006_000)
    )
    snap = PluginsSnapshotResponse.from_control_message(snap_msg)
    assert len(snap.plugin_rows) == 4
    # All projected item_ids are unique and wire-safe.
    wire_ids = [r.item_id for r in snap.plugin_rows]
    assert len(set(wire_ids)) == 4
    assert wire_ids[0].startswith("pid:")
    assert wire_ids[1].startswith("pid:")

    # Select and read README via hashed wire ID -> reverse map resolves raw ID seamlessly!
    sel_msg = await handler.handle_message_async(
        PluginsCommandRequest(action="select_item", item_id=wire_ids[0]).to_control_message(
            "c-1", 1_900_000_006_000
        )
    )
    sel = PluginsCommandResponse.from_control_message(sel_msg)
    assert sel.accepted is True
    assert sel.snapshot is not None
    assert sel.snapshot.selected_item_id == wire_ids[0]

    rd_msg = await handler.handle_message_async(
        PluginsCommandRequest(action="read_readme", installation_id=wire_ids[0]).to_control_message(
            "c-2", 1_900_000_006_000
        )
    )
    rd = PluginsCommandResponse.from_control_message(rd_msg)
    assert rd.accepted is True
    assert rd.snapshot is not None
    assert f"readme-for:{long_id}" in rd.snapshot.readme_text


def test_python_protocol_negative_parity_with_rust():
    snap_msg = decode_control_frame(
        (FIXTURES_DIR / "plugins_snapshot_response.json").read_bytes()
    )
    # Unsupported schema_version MUST be reported BEFORE nested row key errors (Rust parity).
    v2_payload = dict(snap_msg.payload)
    v2_payload["schema_version"] = 2
    v2_payload["plugin_rows"] = [{"future_v2_only_key": True}]
    with pytest.raises(ControlProtocolError) as exc:
        PluginsSnapshotResponse.from_payload(v2_payload)
    assert exc.value.code == "unsupported_plugins_schema_version"

    # Duplicate item_id rejected.
    dup_payload = dict(snap_msg.payload)
    dup_payload["plugin_rows"] = [snap_msg.payload["plugin_rows"][0], snap_msg.payload["plugin_rows"][0]]
    with pytest.raises(ControlProtocolError) as exc:
        PluginsSnapshotResponse.from_payload(dup_payload)
    assert exc.value.code == "invalid_plugins_item_id"

    # Dangling selected_item_id rejected.
    dangling = dict(snap_msg.payload, selected_item_id="missing-id")
    with pytest.raises(ControlProtocolError) as exc:
        PluginsSnapshotResponse.from_payload(dangling)
    assert exc.value.code == "invalid_plugins_item_id"

    # Command response revision mismatch & accepted+reason rejected.
    resp_msg = decode_control_frame(
        (FIXTURES_DIR / "plugins_command_response.json").read_bytes()
    )
    with pytest.raises(ControlProtocolError) as exc:
        PluginsCommandResponse.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "plugins.command.response",
                "r-mismatch",
                None,
                dict(resp_msg.payload, revision=999),
            )
        )
    assert exc.value.code == "invalid_payload_field"

    with pytest.raises(ControlProtocolError) as exc:
        PluginsCommandResponse.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "plugins.command.response",
                "r-acc-reason",
                None,
                dict(resp_msg.payload, reason="nope"),
            )
        )
    assert exc.value.code == "invalid_payload_field"

    # C0 / DEL / C1 control characters rejected in query and identifiers.
    for bad in ("\x00", "\x1b", "\x7f", "\u009b"):
        with pytest.raises(ControlProtocolError) as exc:
            PluginsCommandRequest(action="set_query", query=f"q{bad}z").validate()
        assert exc.value.code == "invalid_plugins_query"
        with pytest.raises(ControlProtocolError) as exc:
            PluginsCommandRequest(action="select_item", item_id=f"id{bad}z").validate()
        assert exc.value.code == "invalid_plugins_item_id"

    # Multi-byte Unicode scalar boundary passes at MAX_PLUGINS_QUERY_CHARS and fails at +1.
    PluginsCommandRequest(action="set_query", query="é" * MAX_PLUGINS_QUERY_CHARS).validate()
    with pytest.raises(ControlProtocolError) as exc:
        PluginsCommandRequest(action="set_query", query="é" * (MAX_PLUGINS_QUERY_CHARS + 1)).validate()
    assert exc.value.code == "invalid_plugins_query"
