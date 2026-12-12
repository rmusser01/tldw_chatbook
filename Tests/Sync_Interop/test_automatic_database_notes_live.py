"""Timed Notes exchange with authenticated tldw_server and persisted Chatbook state."""

import asyncio
from functools import partial

import pytest
from textual.app import App

from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
from Tests.Sync_Interop import test_owned_workspaces_live as workspaces
from Tests.Sync_Interop import test_settings_database_notes_companion as notes
from tldw_chatbook.Sync_Interop import notes_purge_sync
from tldw_chatbook.app_lifecycle import LifecycleMixin
from tldw_chatbook.app_startup import schedule_enrolled_notes_polls

pytestmark = workspaces.pytestmark
reading_home = workspaces.reading_home
BUTTON = "#settings-automatic-notes"


class TimedChatbook(App):
    """Mount the application's deferred timer and worker without opening Settings."""

    _poll_enrolled_notes_deletions = LifecycleMixin._poll_enrolled_notes_deletions

    def __init__(self, device):
        super().__init__()
        self.chachanotes_db = device.db
        self.server_sync_service = device.app.server_sync_service
        self.manual_sync_control_service = device.app.manual_sync_control_service
        self.reading_bookmark_sync = device.app.reading_bookmark_sync
        self.finished = asyncio.Queue()

    def on_mount(self):
        schedule_enrolled_notes_polls(self, 0.25)

    def run_worker(self, work, **kwargs):
        if kwargs.get("group") == "notes_deletion_feed":

            async def timed():
                await work
                self.finished.put_nowait(True)

            return super().run_worker(timed(), **kwargs)
        return super().run_worker(work, **kwargs)

    async def tick(self):
        await asyncio.wait_for(self.finished.get(), timeout=180)


async def toggle(device):
    async with device.screen("settings") as (screen, pilot):
        return await notes._confirm_action(screen, pilot, BUTTON)


@pytest.mark.parametrize("reading_home", ["research_quick_notes"], indirect=True)
@pytest.mark.timeout(900)
async def test_automatic_notes_in_both_directions_without_manual_runs(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    monkeypatch.setattr(
        notes_purge_sync,
        "replica_proof",
        partial(notes_purge_sync.replica_proof, keyring_backend=FakeKeyring()),
    )
    desktop = tmp_path / "desktop"
    base = "/api/v1/notes/"

    def server(note_id):
        return home.get(base + note_id).raise_for_status().json()

    def change(note_id, text):
        row = server(note_id)
        return (
            home.put(
                base + note_id,
                headers={"expected-version": str(row["version"])},
                json={"title": row["title"], "content": text},
            )
            .raise_for_status()
            .json()
        )

    async with workspaces.chatbook(desktop, url, key, monkeypatch) as (device, _, _):
        local = device.db.add_note("Local", "Written in Chatbook")
        remote = (
            home.post(base, json={"title": "Server", "content": "Written at home"})
            .raise_for_status()
            .json()["id"]
        )
        await device.enroll()
        await notes._enable(device, [])
        assert device.db.get_note_by_id(remote) is None
        rows = await toggle(device)
        assert rows["Automatic Notes sync"] == "On", rows
        assert device.db.get_note_by_id(remote) is None
        app = TimedChatbook(device)
        async with app.run_test():
            await app.tick()
            assert server(local)["content"] == "Written in Chatbook"
            assert device.db.get_note_by_id(remote)["content"] == "Written at home"
            row = device.db.get_note_by_id(remote)
            device.db.update_note(
                remote, {"content": "Edited in Chatbook 筆記"}, row["version"]
            )
            change(local, "Edited on the server\n")
            await app.tick()
            assert server(remote)["content"] == "Edited in Chatbook 筆記"
            assert (
                device.db.get_note_by_id(local)["content"] == "Edited on the server\n"
            )
            versions = (server(local)["version"], server(remote)["version"])

    change(local, "Only the server changed")
    async with workspaces.chatbook(desktop, url, key, monkeypatch) as (device, _, _):
        app = TimedChatbook(device)
        async with app.run_test():
            await app.tick()
        assert device.db.get_note_by_id(local)["content"] == "Only the server changed"
        assert (server(local)["version"], server(remote)["version"]) == (
            versions[0] + 1,
            versions[1],
        )
        rows = await toggle(device)
        assert (
            rows["Automatic Notes sync"] == "Off"
            and rows["Database Notes sync"] == "Enabled"
        )
        change(local, "Wait for manual sync")
        row = device.db.get_note_by_id(remote)
        device.db.update_note(
            remote, {"content": "Keep this edit local"}, row["version"]
        )
        app = TimedChatbook(device)
        async with app.run_test():
            await app.tick()
        assert server(remote)["content"] == "Edited in Chatbook 筆記"
        assert device.db.get_note_by_id(local)["content"] == "Only the server changed"
