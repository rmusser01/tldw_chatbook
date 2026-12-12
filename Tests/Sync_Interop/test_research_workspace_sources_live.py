"""Exchange Research source associations through native readers on an authenticated home."""

import asyncio
from contextlib import contextmanager
from uuid import uuid4

import httpx
import pytest

from Tests.Sync_Interop import test_owned_workspaces_live as workspaces
from Tests.Sync_Interop.test_settings_binary_companion import settings
from Tests.UI.app_factory import set_runtime_source_state
from tldw_chatbook.Media.media_reading_scope_service import MediaReadingScopeService
from tldw_chatbook.Research_Workspace.local_adapter import LocalResearchWorkspaceAdapter
from tldw_chatbook.Sync_Interop.reading_control import ReadingUnavailable
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Settings_Modules.reading_sync import _capture, _run
from tldw_chatbook.runtime_policy.types import RuntimeSourceState

pytestmark = workspaces.pytestmark
reading_home = workspaces.reading_home
SYNC = "/api/v1/sync/research-workspace-sources"
PURPOSE = "research-workspace-sources"
WORKSPACES = workspaces.PRODUCT
MEDIA = "/api/v1/media"
SOURCE_BUTTON = "#settings-research-workspace-sources"
SOURCE_LABEL = "Research workspace sources…"


@contextmanager
def local_research(device):
    """Open the Local Research and Media owners in this installation's profile."""
    app = device.app
    previous = app.runtime_policy.state
    set_runtime_source_state(app, RuntimeSourceState(active_source="local"))
    # The device fixture supplies its file-backed Media owner after app construction.
    app.local_media_reading_service.media_db = app.media_db
    media_scope = MediaReadingScopeService(
        local_service=app.local_media_reading_service,
        server_service=app.server_media_reading_service,
        policy_enforcer=app.service_policy_enforcer,
        sync_scope_service=app.sync_scope_service,
    )
    try:
        yield LocalResearchWorkspaceAdapter(
            app.workspace_registry_service,
            media_scope_service=media_scope,
            operation_store=app.research_source_operation_store,
            association_scheduler=app.research_source_association_scheduler,
        )
    finally:
        set_runtime_source_state(app, previous)


async def exchange(device, *, review=False):
    screen = SettingsScreen(device.app)
    action = await asyncio.to_thread(
        _capture, screen, PURPOSE + ("-review" if review else "")
    )
    return await asyncio.to_thread(_run, screen, action)


async def enroll_workspaces(device):
    await device.enroll()
    await workspaces.exchange(device)
    await workspaces.exchange(device)


async def sync_media(device):
    await settings(device, "#settings-manual-sync-media", "Sync Media files now")


def create_local_media(device, directory, filename, content, title):
    path = directory / filename
    path.write_bytes(content)
    result = device.app.local_media_reading_service.add_media(
        media_type="document", file_paths=[str(path)], title=title
    )
    assert result["status"] == "success", result
    return result["items"][0]["media_id"]


def create_home_media(home, filename, content, title, *, headers=None):
    result = (
        home.post(
            MEDIA + "/add",
            data={
                "media_type": "document",
                "perform_analysis": "false",
                "perform_chunking": "false",
                "keep_original_file": "true",
                "title": title,
            },
            files={"files": (filename, content, "text/plain")},
            headers=headers,
        )
        .raise_for_status()
        .json()["results"][0]
    )
    return result["db_id"]


async def attach(research, ref, media_id, *, selected=True):
    operation = await research.attach_existing(
        ref,
        catalog_item_id=str(media_id),
        desired_selected=selected,
        idempotency_key=str(uuid4()),
    )
    assert operation.workspace_source_id, operation
    return operation.workspace_source_id


def originals(home, path):
    """Read the backing bytes through the native source IDs in their displayed order."""
    rows = home.get(path).raise_for_status().json()
    return [
        (home.get(f"{MEDIA}/{row['media_id']}/file").raise_for_status().content, row)
        for row in rows
    ]


async def local_originals(device, research, ref):
    page = await research.list_sources(ref)
    assert page.total == len(page.items)
    return [
        (
            device.app.local_media_reading_service.download_media_file(
                int(row.catalog_item_id)
            )["content"],
            row,
        )
        for row in page.items
    ]


@pytest.mark.parametrize("reading_home", ["research_sources"], indirect=True)
async def test_two_native_research_libraries_hold_then_exchange_order_selection_and_removals(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    desktop, laptop = tmp_path / "desktop", tmp_path / "laptop"
    name, title = "Hillside survey", "Field notes"
    a, b, c = b"Local slope A\r\n", b"Local slope B\r\n", b"Home transect C\r\n"
    # Reserve the first two native home IDs. Matching numeric IDs and titles must
    # never make the references eligible or determine which original opens.
    c_home = create_home_media(home, "c.txt", c, title)
    create_home_media(home, "other.txt", b"Unrelated home record", title)
    async with workspaces.chatbook(desktop, url, key, monkeypatch) as (
        device,
        registry,
        _,
    ):
        with local_research(device) as research:
            ref = (await research.create_workspace(name=name)).ref
            a_local = create_local_media(device, desktop, "a.txt", a, title)
            b_local = create_local_media(device, desktop, "b.txt", b, title)
            a_source = await attach(research, ref, a_local)
            b_source = await attach(research, ref, b_local)
            assert registry.get_workspace_scope(ref.workspace_id) is None
        await enroll_workspaces(device)
        home_id = workspaces.home_rows(home)[name]["id"]
        path = f"{WORKSPACES}/{home_id}/sources"
        with pytest.raises(ReadingUnavailable, match="Media"):
            await exchange(device)
        await settings(device, "#settings-manual-sync-media", "Enable Media file sync")
        await settings(device, SOURCE_BUTTON, SOURCE_LABEL, allow_hold=True)
        assert home.get(path).raise_for_status().json() == []
        await settings(device, SOURCE_BUTTON, SOURCE_LABEL, allow_hold=True)
        assert home.get(path).raise_for_status().json() == []
        await sync_media(device)
        await exchange(device)
        assert await exchange(device, review=True) == []
        pairs = originals(home, path)
        assert [row["selected"] for _, row in pairs] == [True, True]
        sources = dict(pairs)
        assert sources[a]["id"] != a_source and sources[b]["id"] != b_source
        assert {sources[a]["media_id"], sources[b]["media_id"]}.isdisjoint(
            {a_local, b_local}
        )

        with local_research(device) as research:
            await research.reorder_sources(ref, (b_source, a_source))
        await exchange(device)
        assert [data for data, _ in originals(home, path)] == [b, a]

    async with workspaces.chatbook(desktop, url, key, monkeypatch) as (
        device,
        registry,
        _,
    ):
        with local_research(device) as research:
            page = await research.list_sources(ref)
            assert [(r.source_id, r.selected) for r in page.items] == [
                (b_source, True),
                (a_source, True),
            ]
            assert registry.get_workspace_scope(ref.workspace_id) is None

    # An independent workspace and two same-title files occupy the sender's native IDs.
    async with workspaces.chatbook(laptop, url, key, monkeypatch) as (
        device,
        registry,
        _,
    ):
        with local_research(device) as research:
            decoy = (await research.create_workspace(name="Independent survey")).ref
            for filename in ("decoyA.txt", "decoyB.txt"):
                create_local_media(device, laptop, filename, filename.encode(), title)
        assert decoy.workspace_id == ref.workspace_id
        await enroll_workspaces(device)
        peer_ref = (await workspaces.local_rows(research))[name].ref
        assert peer_ref != decoy
        with pytest.raises(ReadingUnavailable, match="Media"):
            await exchange(device)
        await settings(device, "#settings-manual-sync-media", "Enable Media file sync")
        await exchange(device)
        await exchange(device)
        pending = await exchange(device, review=True)
        assert pending
        with local_research(device) as research:
            assert (await research.list_sources(peer_ref)).total == 0

    async with workspaces.chatbook(laptop, url, key, monkeypatch) as (
        device,
        registry,
        _,
    ):
        assert await exchange(device, review=True) == pending
        await sync_media(device)
        await exchange(device)
        assert await exchange(device, review=True) == []
        with local_research(device) as research:
            restored = await local_originals(device, research, peer_ref)
            assert [data for data, _ in restored] == [b, a]
            assert registry.get_workspace_scope(peer_ref.workspace_id) is None
            assert all(row.selected for _, row in restored)
            rows = dict(restored)
            assert {r.source_id for _, r in restored}.isdisjoint({a_source, b_source})
            assert {int(r.catalog_item_id) for _, r in restored}.isdisjoint(
                {a_local, b_local}
            )
            assert (await research.list_sources(decoy)).total == 0

        # The native home attaches an existing Media record and selects a subset.
        home.post(
            path,
            json={
                "id": "home-chosen-source",
                "media_id": c_home,
                "title": title,
                "source_type": "document",
                "position": 2,
                "selected": False,
            },
        ).raise_for_status()
        home.put(
            path + "/reorder",
            json={
                "ordered_ids": [
                    "home-chosen-source",
                    sources[a]["id"],
                    sources[b]["id"],
                ]
            },
        ).raise_for_status()
        home.put(
            path + "/selection", json={"selected_ids": [sources[b]["id"]]}
        ).raise_for_status()
        # A known target has become inaccessible on this installation. Applying
        # only the other two changes would expose a different Research scope.
        with local_research(device):
            media = device.app.local_media_reading_service
            assert media.delete_media_item(rows[a].catalog_item_id)["ok"]
        await exchange(device)
        [inaccessible] = await exchange(device, review=True)
        assert inaccessible["reason"] == "media_unavailable"
        assert inaccessible["actionable"] is False
        with local_research(device) as research:
            before_restore = await research.list_sources(peer_ref)
            assert [r.source_id for r in before_restore.items] == [
                rows[b].source_id,
                rows[a].source_id,
            ]
            media.restore_media_item(rows[a].catalog_item_id)
        await exchange(device)
        assert await exchange(device, review=True) == []
        with local_research(device) as research:
            restored = await local_originals(device, research, peer_ref)
            assert [(data, row.selected) for data, row in restored] == [
                (c, False),
                (a, False),
                (b, True),
            ]
            assert dict(restored)[c].source_id != "home-chosen-source"
            assert dict(restored)[b].source_id == rows[b].source_id

    # Reopening the native profile preserves the subset and the stable local IDs.
    async with workspaces.chatbook(laptop, url, key, monkeypatch) as (
        device,
        registry,
        _,
    ):
        with local_research(device) as research:
            assert [
                (data, row.selected)
                for data, row in await local_originals(device, research, peer_ref)
            ] == [
                (c, False),
                (a, False),
                (b, True),
            ]
            await research.set_selected_scope(peer_ref, ())
            await research.remove_source(peer_ref, rows[b].source_id)
            assert (
                device.app.local_media_reading_service.download_media_file(
                    int(rows[b].catalog_item_id)
                )["content"]
                == b
            )
        await exchange(device)
        assert [(data, row["selected"]) for data, row in originals(home, path)] == [
            (c, False),
            (a, False),
        ]
        assert (
            home.get(f"{MEDIA}/{sources[b]['media_id']}/file")
            .raise_for_status()
            .content
            == b
        )
        home.delete(path + "/" + sources[a]["id"]).raise_for_status()
        await exchange(device)
        with local_research(device) as research:
            assert [
                (data, row.selected)
                for data, row in await local_originals(device, research, peer_ref)
            ] == [(c, False)]
            assert (
                device.app.local_media_reading_service.download_media_file(
                    int(rows[a].catalog_item_id)
                )["content"]
                == a
            )
            assert registry.get_workspace_scope(peer_ref.workspace_id).empty_is_scoped
            await attach(research, peer_ref, rows[b].catalog_item_id, selected=False)
        await exchange(device)
        assert [(data, row["selected"]) for data, row in originals(home, path)] == [
            (c, False),
            (b, False),
        ]

    async with workspaces.chatbook(laptop, url, key, monkeypatch) as (
        device,
        registry,
        _,
    ):
        with local_research(device) as research:
            assert [
                (data, row.selected)
                for data, row in await local_originals(device, research, peer_ref)
            ] == [(c, False), (b, False)]
            scope = registry.get_workspace_scope(peer_ref.workspace_id)
            assert scope.empty_is_scoped and not scope.items


@pytest.mark.parametrize("reading_home", ["shared_research_sources"], indirect=True)
async def test_shared_source_visibility_follows_owner_edits_and_recipient_access(
    reading_home, tmp_path, monkeypatch
):
    guest, url, _ = reading_home
    owner_id, owner_key = workspaces.register(guest, "researchowner")
    recipient_id, recipient_key = workspaces.register(guest, "researchreader")
    workspaces.grant_recipient_read(tmp_path / "home" / "auth.db", recipient_id)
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
        name = "Shared Field Journal"
        workspace = WORKSPACES + "/fieldwork"
        path = workspace + "/sources"
        (await owner.put(workspace, json={"name": name})).raise_for_status()
        data = b"Original shared source"
        media_id = create_home_media(
            guest, "survey.txt", data, "First survey", headers={"X-API-KEY": owner_key}
        )
        (
            await owner.post(
                path,
                json={
                    "id": "original",
                    "media_id": media_id,
                    "title": "First survey",
                    "source_type": "document",
                    "position": 0,
                },
            )
        ).raise_for_status()
        wrong_account = {"X-TLDW-Expected-User-ID": str(recipient_id)}
        assert (await owner.get(workspace, headers=wrong_account)).status_code == 412
        denied = await owner.put(
            path + "/selection", headers=wrong_account, json={"selected_ids": []}
        )
        assert denied.status_code == 412
        observed = await owner.get(
            path, headers={"X-TLDW-Expected-User-ID": str(owner_id)}
        )
        assert [row["selected"] for row in observed.raise_for_status().json()] == [True]
        org = (
            (await owner.post("/api/v1/orgs", json={"name": "Researchers"}))
            .raise_for_status()
            .json()
        )
        (
            await owner.post(
                f"/api/v1/orgs/{org['id']}/members",
                json={"user_id": recipient_id, "role": "member"},
            )
        ).raise_for_status()
        sharing = workspaces.SHARING + "/workspaces/fieldwork"
        grant = (
            (
                await owner.post(
                    sharing + "/share",
                    json={
                        "share_scope_type": "org",
                        "share_scope_id": org["id"],
                        "access_level": "view_chat",
                    },
                )
            )
            .raise_for_status()
            .json()
        )
        grants = (await owner.get(sharing + "/shares")).raise_for_status().json()
        visible = f"{workspaces.SHARING}/shared-with-me/{grant['id']}/sources"
        assert [
            r["source_id"]
            for r in (await recipient.get(visible)).raise_for_status().json()["items"]
        ] == ["original"]
        assert guest.get(visible).status_code in (401, 403)
        assert (await recipient.get(path)).status_code == 404

        async with workspaces.chatbook(
            tmp_path / "owner", url, owner_key, monkeypatch
        ) as (device, _, _):
            await enroll_workspaces(device)
            await settings(
                device, "#settings-manual-sync-media", "Enable Media file sync"
            )
            await sync_media(device)
            await exchange(device)
            await exchange(device)
            with local_research(device) as research:
                ref = (await workspaces.local_rows(research))[name].ref
                [(content, original)] = await local_originals(device, research, ref)
                assert content == data
                new_media = create_local_media(
                    device,
                    tmp_path / "owner",
                    "second.txt",
                    b"Peer-edited survey",
                    "Second survey",
                )
                await attach(research, ref, new_media)
            await settings(
                device, "#settings-manual-sync-media", "Sync Media files now"
            )
            await exchange(device)
            assert await exchange(device, review=True) == []
            rows = (await owner.get(path)).raise_for_status().json()
            assert rows[0]["id"] == "original" and len(rows) == 2
            visible_rows = (
                (await recipient.get(visible)).raise_for_status().json()["items"]
            )
            assert [r["source_id"] for r in visible_rows] == [r["id"] for r in rows]
            assert [r["title"] for r in visible_rows] == [
                "First survey",
                "Second survey",
            ]

            parent = device.app.reading_bookmark_sync.capture_workspaces().enrollment
            selected = (
                (
                    await owner.get(
                        SYNC + "/readiness",
                        params={
                            "dataset_id": parent.selected["dataset"],
                            "device_id": parent.device,
                        },
                    )
                )
                .raise_for_status()
                .json()
            )
            assert selected["selected"]
            scope = {k: selected[k] for k in ("dataset_id", "device_id", "owner_epoch")}
            assert (await recipient.post(SYNC + "/scan", json=scope)).status_code == 403
            assert guest.post(SYNC + "/scan", json=scope).status_code in (401, 403)

            with local_research(device) as research:
                await research.remove_source(ref, original.source_id)
            await exchange(device)
            [remaining] = (
                (await recipient.get(visible)).raise_for_status().json()["items"]
            )
            assert remaining["source_id"] == rows[1]["id"]
            assert (
                await owner.get(f"{MEDIA}/{media_id}/file")
            ).raise_for_status().content == data

        (
            await recipient.put(
                workspace, json={"name": "Recipient's independent survey"}
            )
        ).raise_for_status()
        async with workspaces.chatbook(
            tmp_path / "recipient", url, recipient_key, monkeypatch
        ) as (device, _, _):
            await enroll_workspaces(device)
            await settings(
                device, "#settings-manual-sync-media", "Enable Media file sync"
            )
            await sync_media(device)
            await exchange(device)
            await exchange(device)
            with local_research(device) as research:
                rows_by_name = await workspaces.local_rows(research)
                assert set(rows_by_name) == {"Recipient's independent survey"}
                assert (
                    await research.list_sources(next(iter(rows_by_name.values())).ref)
                ).total == 0
        assert (await recipient.get(path)).raise_for_status().json() == []
        assert (
            await owner.get(sharing + "/shares")
        ).raise_for_status().json() == grants
        (
            await owner.delete(f"{workspaces.SHARING}/shares/{grant['id']}")
        ).raise_for_status()
        assert (await recipient.get(visible)).status_code in (403, 404)
        assert (await owner.get(path)).raise_for_status().json()[0]["id"] == remaining[
            "source_id"
        ]
