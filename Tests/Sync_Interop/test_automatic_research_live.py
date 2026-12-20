"""Automatic workspace exchange with two populated native libraries and a real home."""

import asyncio
from base64 import b64encode
from functools import partial
from uuid import uuid4

import pytest

from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
from Tests.Sync_Interop import test_owned_workspaces_live as pair
from Tests.Sync_Interop import test_research_chat_details_live as details
from Tests.Sync_Interop import test_research_chat_live as chat
from Tests.Sync_Interop import test_research_studio_files_live as files
from Tests.Sync_Interop import test_research_studio_live as studio
from Tests.Sync_Interop import test_research_workspace_sources_live as sources
from Tests.Sync_Interop import test_workspace_quick_notes_live as quick
from Tests.Sync_Interop.test_automatic_database_notes_live import TimedChatbook
from Tests.Sync_Interop.test_settings_binary_companion import settings
from tldw_chatbook.Research_Workspace.quick_notes import ResearchNoteSaveRequest
from tldw_chatbook.Sync_Interop import notes_purge_sync
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Settings_Modules.reading_sync import _capture, _run
from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

pytestmark = pair.pytestmark
reading_home = pair.reading_home
BUTTON = "#settings-automatic-research"


class TimedResearch(TimedChatbook):
    """Use the real startup poll and interval with the Settings screen closed."""

    def __init__(self, device):
        super().__init__(device)
        self.reading_bookmark_sync = device.app.reading_bookmark_sync

    async def wait_for_pass(self):
        await asyncio.wait_for(self.finished.get(), timeout=420)
        return self.reading_bookmark_sync.last_automatic_research


async def enable(device, purpose):
    """Enroll only. A selected action here would defeat the timer test."""
    screen = SettingsScreen(device.app)
    action = await asyncio.to_thread(_capture, screen, purpose)
    assert not action.selected
    await asyncio.to_thread(_run, screen, action)


@pytest.mark.parametrize("reading_home", ["research_chat_details"], indirect=True)
@pytest.mark.timeout(1800)
async def test_timed_research_both_ways_with_restart_and_stop(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    monkeypatch.setattr(
        notes_purge_sync,
        "replica_proof",
        partial(notes_purge_sync.replica_proof, keyring_backend=FakeKeyring()),
    )
    desktop = tmp_path / "desktop"
    home.put(
        f"{pair.PRODUCT}/observatory", json={"name": "Observatory"}
    ).raise_for_status()
    async with pair.chatbook(desktop, url, key, monkeypatch) as (
        device,
        registry,
        research,
    ):
        with sources.local_research(device) as local:
            ref = (await local.create_workspace(name="Survey")).ref
            wid = ref.workspace_id
            media = sources.create_local_media(
                device, desktop, "field.txt", b"Quartz grains", "Survey"
            )
            sid = await sources.attach(local, ref, media)
        with quick.local_research(device) as local:
            original = await local.save_note(
                ref,
                ResearchNoteSaveRequest(
                    title="Field log", content="Western slope", tags=("Quartz",)
                ),
            )
        store = ResearchStudioStore(registry)
        name, data = files.originals(1)["infographic"]
        image = store.create(
            wid,
            artifact_type="infographic",
            title="Desktop map",
            content="First map",
            source_ids=(sid,),
            file_name=name,
            file_bytes=data,
        )
        db = device.db
        cid = db.add_conversation(
            dict(title="Desktop", scope_type="workspace", workspace_id=wid)
        )
        mid = db.add_message(
            dict(
                conversation_id=cid,
                sender="user",
                content="Field photo",
                image_data=details.PNG,
                image_mime_type="image/png",
                attachment_display_name="field.png",
            )
        )
        private = db.add_conversation({"title": "Personal only"})

        await device.enroll()
        await quick.database_notes._enable(device, [])
        await settings(
            device,
            "#settings-automatic-notes",
            "Start automatic Notes sync",
            allow_hold=True,
        )
        await settings(
            device,
            "#settings-manual-sync-media",
            "Enable Media file sync",
            allow_hold=True,
        )
        await settings(
            device,
            "#settings-automatic-media",
            "Start automatic Media sync",
            allow_hold=True,
        )
        for purpose in (
            "owned-workspaces",
            "research-workspace-sources",
            "research-workspace-chat",
            "research-workspace-chat-details",
            "research-quick-notes",
            "research-studio",
            "research-studio-files",
        ):
            await enable(device, purpose)
        await settings(device, BUTTON, "Automatic Research sync…", allow_hold=True)
        assert device.app.reading_bookmark_sync.capture_automatic_research().active
        assert set(pair.home_rows(home)) == {"Observatory"}
        assert set(await pair.local_rows(research)) == {"Survey"}

        timer = TimedResearch(device)
        async with timer.run_test():
            result = await timer.wait_for_pass()
            first = pair.home_rows(home)
            assert set(first) == {"Observatory", "Survey"}, result
            local_rows = await pair.local_rows(research)
            assert local_rows.keys() == first.keys()
            server_id = first["Survey"]["id"]
            path = f"{pair.PRODUCT}/{server_id}"
            scope = dict(scope_type="workspace", workspace_id=server_id)
            assert (
                sources.originals(home, path + "/sources")[0][0] == b"Quartz grains"
            ), result
            [source] = home.get(path + "/sources").raise_for_status().json()
            [note] = home.get(path + "/notes").raise_for_status().json()
            assert note["content"] == "Western slope"
            assert (
                home.get(
                    f"{chat.CHATS}{cid}/messages/{mid}/attachments/0", params=scope
                )
                .raise_for_status()
                .content
                == details.PNG
            )
            assert home.get(chat.CHATS + private).status_code == 404
            [row] = home.get(path + "/artifacts").raise_for_status().json()
            assert (
                home.get(
                    f"{path}/artifacts/{row['id']}/file",
                    params={"version": row["version"]},
                )
                .raise_for_status()
                .content
                == data
            )

            registry.update_workspace_metadata(
                local_rows["Observatory"].ref.workspace_id, description="Edited locally"
            )
            pair.home_edit(home, first["Survey"], description="Edited at home")
            home.put(
                path + "/sources/selection", json={"selected_ids": []}
            ).raise_for_status()
            home.put(
                f"{path}/notes/{note['id']}",
                json=dict(
                    version=note["version"],
                    title="Home log",
                    content="Eastern ridge",
                    keywords=["Basalt"],
                ),
            ).raise_for_status()
            reply = (
                home.post(
                    f"{chat.CHATS}{cid}/messages",
                    params=scope,
                    json=dict(
                        id=str(uuid4()),
                        role="user",
                        content="From home",
                        attachments=[
                            dict(
                                display_name="home.png",
                                mime_type="image/png",
                                data_base64=b64encode(details.PNG).decode(),
                            )
                        ],
                    ),
                )
                .raise_for_status()
                .json()["id"]
            )
            home.post(
                path + "/artifacts", json=studio._generated("report", source, server_id)
            ).raise_for_status()
            new_name, new_data = files.originals(2)["infographic"]
            home.put(
                f"{path}/artifacts/{row['id']}/file",
                params={"version": row["version"], "filename": new_name},
                content=new_data,
                headers={"Content-Type": "application/octet-stream"},
            ).raise_for_status()
            result = await timer.wait_for_pass()
            assert (
                pair.home_rows(home)["Observatory"]["description"] == "Edited locally"
            ), result
            assert registry.get_workspace(wid).description == "Edited at home"
            assert db.get_message_by_id(reply)["content"] == "From home"
            assert details.read_files(db, reply) == [
                (details.PNG, "image/png", "home.png")
            ]
            cards = {card.title: card for card in store.list(wid)[0]}
            assert cards["Home report"].source_ids == (sid,), result
            changed = cards[image.title]
            assert (
                store.read_file(wid, changed.id, expected_version=changed.version)
                == new_data
            )
            assert (
                len(store.versions(wid, changed.id, expected_version=changed.version))
                == 2
            )

        with sources.local_research(device) as local:
            [received] = (await local.list_sources(ref)).items
            assert received.source_id == sid and not received.selected
        with quick.local_research(device) as local:
            received_note = (await quick.local_notes(local, ref))["Home log"]
            assert (
                received_note.note_id == original.note_id
                and received_note.content == "Eastern ridge"
            )

    pair.home_edit(home, pair.home_rows(home)["Survey"], description="While away")
    async with pair.chatbook(desktop, url, key, monkeypatch) as (
        device,
        registry,
        research,
    ):
        timer = TimedResearch(device)
        async with timer.run_test():
            result = await timer.wait_for_pass()
            assert registry.get_workspace(wid).description == "While away", result
        await settings(device, BUTTON, "Automatic Research sync…", allow_hold=True)
        control = device.app.reading_bookmark_sync
        assert (
            control.capture_automatic_research().grant is None
            and control.capture_workspaces().selected
        )
        pair.home_edit(home, pair.home_rows(home)["Survey"], description="Server only")
        registry.update_workspace_metadata(
            (await pair.local_rows(research))["Observatory"].ref.workspace_id,
            description="Local only",
        )
        timer = TimedResearch(device)
        async with timer.run_test():
            assert await timer.wait_for_pass() is None
        assert registry.get_workspace(wid).description == "While away"
        assert pair.home_rows(home)["Observatory"]["description"] == "Edited locally"


@pytest.mark.parametrize("reading_home", ["shared_workspaces"], indirect=True)
@pytest.mark.timeout(900)
async def test_metadata_only_updates_owned_share_and_leaves_conflicts_for_review(
    reading_home, tmp_path, monkeypatch
):
    home, url, _ = reading_home
    _, key = pair.register(home, "researchowner")
    recipient, reader_key = pair.register(home, "researchreader")
    pair.grant_recipient_read(tmp_path / "home" / "auth.db", recipient)
    owner = {"X-API-KEY": key}
    reader = {"X-API-KEY": reader_key}
    org = (
        home.post("/api/v1/orgs", headers=owner, json={"name": "Field team"})
        .raise_for_status()
        .json()
    )
    home.post(
        f"/api/v1/orgs/{org['id']}/members",
        headers=owner,
        json={"user_id": recipient, "role": "member"},
    ).raise_for_status()
    path = f"{pair.PRODUCT}/observations"
    home.put(path, headers=owner, json={"name": "Fieldwork"}).raise_for_status()
    grant = (
        home.post(
            f"{pair.SHARING}/workspaces/observations/share",
            headers=owner,
            json={
                "share_scope_type": "org",
                "share_scope_id": org["id"],
                "access_level": "view_chat",
            },
        )
        .raise_for_status()
        .json()
    )

    async def tick(device):
        timer = TimedResearch(device)
        async with timer.run_test():
            result = await timer.wait_for_pass()
            assert result is not None
            return result[1]

    async with pair.chatbook(tmp_path / "owner", url, key, monkeypatch) as (
        device,
        registry,
        local,
    ):
        await device.enroll()
        await enable(device, "owned-workspaces")
        await settings(device, BUTTON, "Automatic Research sync…", allow_hold=True)
        await tick(device)
        ref = (await pair.local_rows(local))["Fieldwork"].ref
        await local.update_workspace(ref, name="Field trip")
        ResearchStudioStore(registry).create(
            ref.workspace_id,
            artifact_type="summary",
            title="Private",
            content="Local notes",
        )
        await tick(device)
        [shared] = (
            home.get(f"{pair.SHARING}/shared-with-me", headers=reader)
            .raise_for_status()
            .json()["items"]
        )
        assert (shared["workspace_name"], shared["share_id"]) == (
            "Field trip",
            grant["id"],
        )
        assert (
            home.get(path + "/artifacts", headers=owner).raise_for_status().json() == []
        )
        row = home.get(path, headers=owner).raise_for_status().json()
        home.patch(
            path, headers=owner, json={"version": row["version"], "name": "Home title"}
        ).raise_for_status()
        await local.update_workspace(ref, name="Local title")
        assert "held for review 1" in await tick(device)
        [conflict] = await pair.exchange(device, review=True)
        assert conflict["local"]["name"] == "Local title"
        assert conflict["record"]["name"] == "Home title"
        assert (await local.get_workspace(ref)).name == "Local title"
        assert (
            home.get(path, headers=owner).raise_for_status().json()["name"]
            == "Home title"
        )

    async with pair.chatbook(tmp_path / "reader", url, reader_key, monkeypatch) as (
        device,
        _,
        local,
    ):
        await device.enroll()
        await enable(device, "owned-workspaces")
        await settings(device, BUTTON, "Automatic Research sync…", allow_hold=True)
        await tick(device)
        assert not await pair.local_rows(local)
