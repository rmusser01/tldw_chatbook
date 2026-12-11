"""Native named workspaces exchanged by Settings with an authenticated home."""

import asyncio
from contextlib import asynccontextmanager, closing
import sqlite3
from uuid import uuid4

import httpx
import pytest

from Tests.Sync_Interop import test_reading_live_interop as live
from Tests.Sync_Interop import test_settings_binary_companion as companion
from Tests.Sync_Interop import test_settings_database_notes_companion as devices
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Research_Workspace.local_adapter import LocalResearchWorkspaceAdapter
from tldw_chatbook.Sync_Interop.reading_control import ReadingUnavailable
from tldw_chatbook.Sync_Interop.reading_exchange import ReadingTransport
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Settings_Modules.reading_sync import _capture, _run
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.integration,
    pytest.mark.bootstrap_profile,
    pytest.mark.loopback_network,
    pytest.mark.timeout(480),
]
reading_home = live.reading_home
PRODUCT = "/api/v1/workspaces"
SYNC = "/api/v1/sync/owned-workspaces"
SHARING = "/api/v1/sharing"


@asynccontextmanager
async def chatbook(directory, url, key, monkeypatch):
    monkeypatch.setattr(devices, "COMPANION_URL", url)
    device = companion.new_device(directory, url, key)
    app = device.app
    registry = app.workspace_registry_service
    try:
        yield device, registry, LocalResearchWorkspaceAdapter(registry)
    finally:
        app.local_workspace_db.close()
        app.media_db.close_connection()
        await app.server_context_provider.close_cached_client()
        await device.close()


async def exchange(device, *, review=False, decision=None):
    screen = SettingsScreen(device.app)
    purpose = "owned-workspaces-review" if review else "owned-workspaces"
    action = await asyncio.to_thread(_capture, screen, purpose)
    return await asyncio.to_thread(_run, screen, action, decision)


async def local_rows(research):
    rows = await research.list_workspaces(include_archived=True)
    return {row.name: row for row in rows}


def home_rows(home):
    rows = home.get(PRODUCT + "/").raise_for_status().json()["items"]
    return {row["name"]: row for row in rows}


def home_edit(home, row, **changes):
    return (
        home.patch(
            f"{PRODUCT}/{row['id']}", json={"version": row["version"], **changes}
        )
        .raise_for_status()
        .json()
    )


@pytest.mark.parametrize("reading_home", ["owned_workspaces"], indirect=True)
async def test_two_populated_installations_and_home_edit_archive_and_reopen(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    flags = home.get("/api/v1/sync/capabilities").raise_for_status().json()
    assert flags["compatibility_flags"].get("owned_workspaces_v1") is True
    desktop, laptop = tmp_path / "desktop", tmp_path / "laptop"
    async with (
        chatbook(desktop, url, key, monkeypatch) as (first, registry, research),
        chatbook(laptop, url, key, monkeypatch) as (second, peer_registry, peer),
    ):
        local = await research.create_workspace(name="Fieldwork", description="Café 🪶")
        independent = await peer.create_workspace(name="Fieldwork indexes")
        shared_native_id = local.ref.workspace_id
        assert independent.ref.workspace_id == shared_native_id == "workspace-local-1"
        original = (
            home.put(f"{PRODUCT}/{shared_native_id}", json={"name": "Observatory"})
            .raise_for_status()
            .json()
        )
        original = home_edit(
            home, original, description="星図", banner_title="Home only"
        )
        note_path = f"{PRODUCT}/{shared_native_id}/notes"
        server_note = (
            home.post(
                note_path, json={"title": "Calibration", "content": "My measurements"}
            )
            .raise_for_status()
            .json()
        )
        local_note = first.db.add_note("Local notebook", "My offline notes")
        membership = registry.link_membership(
            shared_native_id, item_type="note", item_id=local_note, role="note"
        )
        folder = tmp_path / "desktop-project"
        folder.mkdir()
        binding = registry.add_folder_binding(shared_native_id, folder)
        active = registry.get_active_workspace()
        await first.enroll()
        await companion.settings(
            first, "#settings-owned-workspaces", "Owned workspaces…", allow_hold=True
        )
        assert set(await local_rows(research)) == {"Fieldwork"}
        assert set(home_rows(home)) == {"Observatory"}
        await companion.settings(
            first, "#settings-owned-workspaces", "Owned workspaces…", allow_hold=True
        )
        first_link = await local_rows(research)
        at_home = home_rows(home)
        assert set(first_link) == set(at_home) == {"Fieldwork", "Observatory"}
        assert at_home["Fieldwork"]["id"] != shared_native_id
        assert first_link["Observatory"].ref.workspace_id != shared_native_id
        assert first_link["Observatory"].description == "星図"
        assert at_home["Fieldwork"]["description"] == "Café 🪶"
        assert registry.get_active_workspace() == active
        assert (
            registry.list_runtime_bindings(first_link["Observatory"].ref.workspace_id)
            == ()
        )
        assert (
            registry.get_workspace(
                first_link["Observatory"].ref.workspace_id
            ).assistant_defaults
            is None
        )
        assert home.get(note_path).raise_for_status().json() == [server_note]

        await second.enroll()
        enrolled = first.app.reading_bookmark_sync.capture_workspaces().enrollment
        pending = second.app.reading_bookmark_sync.capture_workspaces().enrollment
        scope = {
            "dataset_id": enrolled.selected["dataset"],
            "device_id": pending.device,
        }
        readiness = (
            home.get(SYNC + "/readiness", params=scope).raise_for_status().json()
        )
        assert readiness == {
            **scope,
            "owner_epoch": enrolled.selected["owner_epoch"],
            "selected": False,
        }
        denied = home.post(
            SYNC + "/scan", json={**scope, "owner_epoch": readiness["owner_epoch"]}
        )
        assert denied.status_code == 403
        await exchange(second)
        await exchange(second)
        await exchange(first)
        peer_rows = await local_rows(peer)
        assert (
            set(peer_rows)
            == set(home_rows(home))
            == {"Fieldwork", "Fieldwork indexes", "Observatory"}
        )
        assert peer_rows["Fieldwork"].ref != independent.ref
        assert (
            peer_registry.list_runtime_bindings(peer_rows["Fieldwork"].ref.workspace_id)
            == ()
        )
        assert (
            peer_registry.list_workspace_memberships(
                peer_rows["Fieldwork"].ref.workspace_id
            )
            == ()
        )

        remote = home_edit(home, original, name="天文台", archived=True)
        await research.update_workspace(local.ref, name="Field notes")
        await exchange(first)
        assert (await research.get_workspace(first_link["Observatory"].ref)).archived
        assert home_rows(home)["Field notes"]["id"] == at_home["Fieldwork"]["id"]
        assert home_rows(home)["天文台"]["id"] == shared_native_id
        assert home_rows(home)["天文台"]["banner_title"] == "Home only"

        await research.archive_workspace(local.ref)
        await research.restore_workspace(first_link["Observatory"].ref)
        await exchange(first)
        assert home_rows(home)["Field notes"]["archived"] is True
        restored = home_rows(home)["天文台"]
        assert restored["id"] == remote["id"] and restored["archived"] is False
        home_edit(home, home_rows(home)["Field notes"], archived=False)
        await exchange(first)
        await exchange(second)
        assert (await research.get_workspace(local.ref)).archived is False
        assert registry.list_workspace_memberships(shared_native_id) == (membership,)
        assert [
            b.binding_id for b in registry.list_folder_bindings(shared_native_id)
        ] == [binding.binding_id]
        assert home.get(note_path).raise_for_status().json() == [server_note]
        assert await exchange(first, review=True) == []
        count = len(home_rows(home))
        await exchange(first)
        assert len(home_rows(home)) == count
        offline_id = (await local_rows(peer))["天文台"].ref

    # A fresh reader only has the native Workspace file and no transport.
    database = WorkspaceDB(laptop / "workspaces.sqlite", client_id="offline")
    try:
        offline = LocalResearchWorkspaceAdapter(LocalWorkspaceRegistryService(database))
        reopened = await offline.get_workspace(offline_id)
        assert (reopened.name, reopened.description, reopened.archived) == (
            "天文台",
            "星図",
            False,
        )
        assert DEFAULT_WORKSPACE_ID not in {
            row.ref.workspace_id for row in (await local_rows(offline)).values()
        }
    finally:
        database.close()


@pytest.mark.parametrize("reading_home", ["owned_workspaces"], indirect=True)
async def test_lost_reply_and_concurrent_native_edits_preserve_both_versions(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    directory = tmp_path / "returning"
    transport = ReadingTransport.request
    writes = []

    async def record_write(client, method, path, **kwargs):
        response = await transport(client, method, path, **kwargs)
        if method == "PUT" and path.startswith(SYNC + "/items/"):
            writes.append((path, kwargs["json"]))
        return response

    async def lose_reply(client, method, path, **kwargs):
        response = await record_write(client, method, path, **kwargs)
        if writes:
            raise ConnectionError("Lost workspace write acknowledgement")
        return response

    async with chatbook(directory, url, key, monkeypatch) as (device, _, research):
        local = await research.create_workspace(
            name="Original", description="Fieldwork"
        )
        await device.enroll()
        await exchange(device)
        with monkeypatch.context() as patch:
            patch.setattr(ReadingTransport, "request", lose_reply)
            with pytest.raises(ConnectionError, match="acknowledgement"):
                await exchange(device)
        [staged] = writes
        committed = home_rows(home)["Original"]

    async with chatbook(directory, url, key, monkeypatch) as (device, _, research):
        await research.update_workspace(local.ref, name="Offline rename")
        with monkeypatch.context() as patch:
            patch.setattr(ReadingTransport, "request", record_write)
            await exchange(device)
            await exchange(device)
        assert writes[1] == staged
        assert writes[-1][1]["mutation_id"] != staged[1]["mutation_id"]
        [current] = home_rows(home).values()
        assert current["id"] == committed["id"]
        assert current["version"] == committed["version"] + 1
        assert current["name"] == "Offline rename"

        await research.update_workspace(local.ref, name="Lakeside")
        remote = home_edit(home, current, name="Mountain")
        await exchange(device)
        [conflict] = await exchange(device, review=True)
        assert (conflict["local"]["name"], conflict["record"]["name"]) == (
            "Lakeside",
            "Mountain",
        )
        home_edit(home, remote, name="Mountain survey")
        with pytest.raises(ReadingUnavailable):
            await exchange(device, review=True, decision=(conflict, "local"))
        await exchange(device)
        [fresh] = await exchange(device, review=True)
        assert fresh["record"]["name"] == "Mountain survey"
        assert (await research.get_workspace(local.ref)).name == "Lakeside"
        await exchange(device, review=True, decision=(fresh, "home"))
        assert (await research.get_workspace(local.ref)).name == "Mountain survey"
        assert await exchange(device, review=True) == []
        home.delete(f"{PRODUCT}/{current['id']}").raise_for_status()
        await exchange(device)
        [missing] = await exchange(device, review=True)
        assert missing["reason"] == "missing_from_home"
        assert (await research.get_workspace(local.ref)).name == "Mountain survey"
        await exchange(device)
        assert home_rows(home) == {}


def register(home, username):
    """Register a real user with the disposable SQLite home's public auth route."""
    row = (
        home.post(
            "/api/v1/auth/register",
            json={
                "username": username,
                "email": f"{username}@example.com",
                "password": "!".join(uuid4().hex[:16]) + "Aa9!",
            },
        )
        .raise_for_status()
        .json()
    )
    assert row["api_key"]
    return row["user_id"], row["api_key"]


def grant_recipient_read(auth_db, recipient_id):
    """Provision the one sharing permission in this disposable home's ACL."""
    with closing(sqlite3.connect(auth_db)) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO permissions(name, category) VALUES ('sharing.read', 'sharing')"
        )
        conn.execute(
            """INSERT INTO user_permissions(user_id, permission_id, granted)
               SELECT ?, id, 1 FROM permissions WHERE name = 'sharing.read'""",
            (recipient_id,),
        )


async def product_json(client, method, path, **kwargs):
    response = await client.request(method, path, **kwargs)
    return response.raise_for_status().json()


@pytest.mark.parametrize("reading_home", ["shared_workspaces"], indirect=True)
async def test_owner_updates_shared_original_and_recipient_sync_preserves_access_only(
    reading_home, tmp_path, monkeypatch
):
    unauthenticated, url, _ = reading_home
    _, owner_key = register(unauthenticated, "workspaceowner")
    recipient_id, recipient_key = register(unauthenticated, "workspacereader")
    grant_recipient_read(tmp_path / "home" / "auth.db", recipient_id)
    async with (
        httpx.AsyncClient(
            base_url=url, headers={"X-API-KEY": owner_key}, trust_env=False, timeout=45
        ) as owner,
        httpx.AsyncClient(
            base_url=url,
            headers={"X-API-KEY": recipient_key},
            trust_env=False,
            timeout=45,
        ) as recipient,
    ):
        org = await product_json(
            owner, "POST", "/api/v1/orgs", json={"name": "Field team"}
        )
        await product_json(
            owner,
            "POST",
            f"/api/v1/orgs/{org['id']}/members",
            json={"user_id": recipient_id, "role": "member"},
        )
        uid = "owners-fieldwork"
        workspace = f"{PRODUCT}/{uid}"
        await product_json(
            owner, "PUT", workspace, json={"name": "Shared observations"}
        )
        shares = f"{SHARING}/workspaces/{uid}"
        granted = await product_json(
            owner,
            "POST",
            shares + "/share",
            json={
                "share_scope_type": "org",
                "share_scope_id": org["id"],
                "access_level": "view_chat",
            },
        )
        grants = await product_json(owner, "GET", shares + "/shares")
        listing = f"{SHARING}/shared-with-me"
        [incoming] = (await product_json(recipient, "GET", listing))["items"]
        assert incoming["share_id"] == granted["id"] and incoming["workspace_id"] == uid
        assert incoming["workspace_name"] == "Shared observations"
        assert (await recipient.get(workspace)).status_code == 404
        assert unauthenticated.get(workspace).status_code in (401, 403)
        # A recipient can separately own a workspace with the same native ID.
        await product_json(
            recipient, "PUT", workspace, json={"name": "My own workspace"}
        )

        async with chatbook(
            tmp_path / "recipient", url, recipient_key, monkeypatch
        ) as (device, _, research):
            await device.enroll()
            await exchange(device)
            await exchange(device)
            assert set(await local_rows(research)) == {"My own workspace"}
        async with chatbook(tmp_path / "owner", url, owner_key, monkeypatch) as (
            device,
            _,
            research,
        ):
            await device.enroll()
            await exchange(device)
            await exchange(device)
            rows = await local_rows(research)
            assert set(rows) == {"Shared observations"}
            await research.update_workspace(
                rows["Shared observations"].ref, name="Revised observations"
            )
            await exchange(device)
            enrolled = device.app.reading_bookmark_sync.capture_workspaces().enrollment
            outside = await recipient.post(
                SYNC + "/scan",
                json={
                    "device_id": enrolled.device,
                    "dataset_id": enrolled.selected["dataset"],
                    "owner_epoch": enrolled.selected["owner_epoch"],
                },
            )
            assert outside.status_code == 403
        assert (await product_json(owner, "GET", workspace))[
            "name"
        ] == "Revised observations"
        assert (await product_json(recipient, "GET", workspace))[
            "name"
        ] == "My own workspace"
        [updated] = (await product_json(recipient, "GET", listing))["items"]
        assert updated["workspace_name"] == "Revised observations"
        assert updated["share_id"] == incoming["share_id"]
        assert await product_json(owner, "GET", shares + "/shares") == grants
