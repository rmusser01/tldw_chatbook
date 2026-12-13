"""Two file-backed Chatbooks using the same authenticated seven-family home."""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import pytest

from Tests.Sync_Interop import test_automatic_chat_live as chat
from Tests.Sync_Interop import test_automatic_libraries_live as group
from Tests.Sync_Interop import test_multi_device_stress_live as stress
from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService
from tldw_chatbook.Sync_Interop.sync_state_repository import automatic_profile_reads

# Each case mounts two Textual apps outside the UI test directories.
pytestmark = [*stress.pytestmark, pytest.mark.requires_cleanup]
reading_home = group.reading_home
isolated_replica_keys = group.isolated_replica_keys
app_sqlite_helper = stress.app_sqlite_helper

BODY = b"home original\x00\xff\r\n"
PARTS = [("sample.bin", "application/octet-stream", b"exact\x00bytes")]
_profile = ContextVar("recovery_profile")


@dataclass(frozen=True)
class Records:
    note: str
    chat: str
    media: int
    article: str
    folder: str
    prompt: str


def add_note(home, title):
    return (
        home.post("/api/v1/notes/", json={"title": title, "content": "Original"})
        .raise_for_status()
        .json()["id"]
    )


def seed(home):
    home.put(
        group.workspaces.PRODUCT + "/survey", json={"name": "Survey"}
    ).raise_for_status()
    return Records(
        add_note(home, "Journal"),
        group.files.remote_message(home, PARTS),
        group.files.server_original(home, "Recording", BODY),
        f"{group.bookmarks.NATIVE}/items/{group.bookmarks.home_item(home, 'Article', 'article')}",
        home.post(
            group.collections.PRODUCT, json={"record": group.new_record("Folder")}
        )
        .raise_for_status()
        .json()["id"],
        home.post(group.prompts.PROMPTS, json=group.prompts.server_recipe())
        .raise_for_status()
        .json()["uuid"],
    )


class Replica:
    def __init__(self, installation):
        self.lib, self.folders, self.editor = installation
        self.device = self.lib.device
        self.db = self.device.db
        self.app = self.device.app
        self.media = LocalMediaReadingService(self.app.media_db)

    async def identify(self):
        self.article = self.lib.item("Article")
        self.media_id = stress.local_index(self.device)["Recording"]
        with group.sources.local_research(self.device) as local:
            self.ref = (await group.workspaces.local_rows(local))["Survey"].ref

    async def poll(self):
        """Invoke the same callbacks in production order and propagate any exception."""
        token = _profile.set(self.device.directory)
        try:
            return await self._poll()
        finally:
            _profile.reset(token)

    async def _poll(self):
        service = self.app.server_sync_service
        control = self.app.manual_sync_control_service
        library = self.app.reading_bookmark_sync
        with automatic_profile_reads(self.app.sync_state_repository):
            await service.reconcile_library_note_purges(self.db)
        results = {}
        for name, callback in zip(
            group.PRODUCTS,
            (
                control.poll_automatic_notes,
                control.poll_automatic_chat,
                control.poll_automatic_media,
                library.poll_automatic_reading,
                library.poll_automatic_collections,
                library.poll_automatic_prompts,
                library.poll_automatic_research,
            ),
            strict=True,
        ):
            with automatic_profile_reads(self.app.sync_state_repository):
                results[name] = await callback()
        return results

    def bookmark(self):
        return self.lib.repo.get_detail(self.article)

    def change_bookmark(self, **fields):
        self.lib.repo.update_capture(
            self.article, expected_revision=self.bookmark().revision, changes=fields
        )

    def change_folder(self, uid, **fields):
        row = self.folders.get(uid)
        self.folders.replace(uid, row["revision"], {**row["record"], **fields})

    def workspace(self):
        return self.app.workspace_registry_service.get_workspace(self.ref.workspace_id)

    def trash(self):
        return {row["id"]: row for row in self.db.list_deleted_notes()["items"]}

    def check_state(self, ids, retired):
        assert (ids.note in self.trash()) == retired
        assert (self.db.get_note_by_id(ids.note) is None) == retired
        assert (
            bool(
                self.app.media_db.get_media_by_id(self.media_id, include_trash=True)[
                    "is_trash"
                ]
            )
            == retired
        )
        assert (self.bookmark().status == "archived") == retired
        assert self.folders.get(ids.folder)["record"]["archived"] == retired
        assert (
            bool(self.editor.get_prompt(ids.prompt, include_deleted=True)["deleted"])
            == retired
        )
        assert self.workspace().archived == retired
        if not retired:
            assert self.media.download_media_file(self.media_id)["content"] == BODY


@asynccontextmanager
async def paired(tmp_path, monkeypatch, home, url, key):
    monkeypatch.setattr(group.notes, "COMPANION_URL", url)
    async with (
        AsyncExitStack() as cleanup,
        group.installation(tmp_path / "first", url, key) as left,
        group.installation(tmp_path / "second", url, key) as right,
    ):
        a, b = Replica(left), Replica(right)
        # The installation closes its thread-local handles. After both
        # runtimes stop, release handles owned by the polling workers too.
        for device in (a, b):
            cleanup.callback(device.db.close_idle_connections)
            cleanup.callback(device.app.media_db.close_idle_connections)
        first = await group.enroll(a.lib)
        second = await group.enroll(b.lib)
        assert first[0] != second[0] and first[1] == second[1]
        ids = seed(home)
        await asyncio.gather(a.poll(), b.poll())
        for device in (a, b):
            await device.identify()
            device.check_state(ids, False)
            assert group.files.local_files(device.device, ids.chat) == PARTS
        assert (
            a.db.get_conversation_by_id(ids.chat)["created_at"]
            == b.db.get_conversation_by_id(ids.chat)["created_at"]
        )
        yield a, b, ids
        assert (
            group.enrollment(a.device) == first and group.enrollment(b.device) == second
        )


def messages(home, ids):
    return (
        home.get(f"{chat.CHATS}{ids.chat}/messages")
        .raise_for_status()
        .json()["messages"]
    )


def check_retired_home(home, ids):
    assert group.collections.home_get(home, ids.folder)["record"]["archived"]
    assert group.workspaces.home_rows(home)["Survey"]["archived"]
    assert home.get(ids.article).raise_for_status().json()["status"] == "archived"
    assert group.prompts.home_prompt(home, ids.prompt, deleted=True)["deleted"]
    assert ids.note in {
        row["id"]
        for row in home.get("/api/v1/notes/trash").raise_for_status().json()["items"]
    }
    assert "Recording" not in stress.server_index(home)


async def settle(a, b):
    # A scan can race ahead of the other device's publication.
    await asyncio.gather(a.poll(), b.poll())
    return await asyncio.gather(a.poll(), b.poll())


@pytest.mark.parametrize("reading_home", ["all_libraries"], indirect=True)
@pytest.mark.timeout(1800)
async def test_simultaneous_retirement_and_peer_restore(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    async with paired(tmp_path, monkeypatch, home, url, key) as (a, b, ids):
        store, _, [message] = chat._open(b.db, ids.chat)
        undo, _ = await chat.delete_subtree_off_loop(store, message.id)
        assert a.db.soft_delete_note(ids.note, a.db.get_note_by_id(ids.note)["version"])
        a.media.delete_media_item(a.media_id)
        a.change_folder(ids.folder, archived=True)
        b.change_bookmark(status="archived")
        b.editor.delete_prompt(
            ids.prompt, expected_version=b.editor.get_prompt(ids.prompt)["version"]
        )
        with group.sources.local_research(b.device) as local:
            await local.archive_workspace(b.ref)
        await settle(a, b)
        for device in (a, b):
            device.check_state(ids, True)
        assert len(messages(home, ids)) == 1
        assert group.files.local_files(a.device, ids.chat) == PARTS
        check_retired_home(home, ids)

        await chat.restore_subtree_off_loop(store, undo)
        assert b.db.restore_note(ids.note, b.trash()[ids.note]["version"])
        b.media.restore_media_item(b.media_id)
        b.change_folder(ids.folder, archived=False)
        a.change_bookmark(status="saved")
        a.editor.restore_deleted_prompt(
            ids.prompt,
            expected_version=a.editor.get_prompt(ids.prompt, include_deleted=True)[
                "version"
            ],
        )
        with group.sources.local_research(a.device) as local:
            await local.restore_workspace(a.ref)
        await settle(a, b)
        for device in (a, b):
            device.check_state(ids, False)
            assert group.files.local_files(device.device, ids.chat) == PARTS
        assert group.server_note(home, ids.note)["content"] == "Original"
        assert (
            home.get(f"/api/v1/media/{ids.media}/file").raise_for_status().content
            == BODY
        )
        assert not group.collections.home_get(home, ids.folder)["record"]["archived"]
        assert not group.workspaces.home_rows(home)["Survey"]["archived"]
        assert home.get(ids.article).raise_for_status().json()["status"] == "saved"
        assert not group.prompts.home_prompt(home, ids.prompt)["deleted"]
        assert len(messages(home, ids)) == 1
        pending, _ = await chat.delete_subtree_off_loop(store, message.id)
        chat.settle_delete_receipt(store.persistence, pending.receipt_id, "done")
        await b.poll()
        await a.poll()
        assert messages(home, ids) == []
        assert a.db.get_message_by_id(message.persisted_message_id) is None


def edit_all(replica, ids, label):
    db = replica.db
    assert db.update_note(
        ids.note, {"content": label}, db.get_note_by_id(ids.note)["version"]
    )
    assert db.update_conversation(
        ids.chat, {"title": label}, db.get_conversation_by_id(ids.chat)["version"]
    )
    ok, reason = replica.media.update_media_metadata(replica.media_id, title=label)
    assert ok, reason
    replica.change_bookmark(title=label)
    replica.change_folder(ids.folder, description=label)
    replica.editor.update_prompt(ids.prompt, {"details": label})
    replica.app.workspace_registry_service.update_workspace_metadata(
        replica.ref.workspace_id, description=label
    )


def check_device(replica, ids, label):
    assert replica.db.get_note_by_id(ids.note)["content"] == label
    assert replica.db.get_conversation_by_id(ids.chat)["title"] == label
    assert group.files.local_files(replica.device, ids.chat) == PARTS
    assert replica.app.media_db.get_media_by_id(replica.media_id)["title"] == label
    assert replica.media.download_media_file(replica.media_id)["content"] == BODY
    assert replica.bookmark().title == label
    assert replica.folders.get(ids.folder)["record"]["description"] == label
    assert replica.editor.get_prompt(ids.prompt)["details"] == label
    assert replica.workspace().description == label


def check_home(home, ids, label):
    assert group.server_note(home, ids.note)["content"] == label
    assert home.get(chat.CHATS + ids.chat).raise_for_status().json()["title"] == label
    assert stress.server_index(home) == {label: ids.media}
    assert (
        home.get(f"/api/v1/media/{ids.media}/file").raise_for_status().content == BODY
    )
    assert home.get(ids.article).raise_for_status().json()["title"] == label
    assert (
        group.collections.home_get(home, ids.folder)["record"]["description"] == label
    )
    assert group.prompts.home_prompt(home, ids.prompt)["details"] == label
    assert group.workspaces.home_rows(home)["Survey"]["description"] == label


@pytest.mark.parametrize("reading_home", ["seven_recovery"], indirect=True)
@pytest.mark.timeout(2700)
async def test_cold_rollback_keeps_later_edits_and_never_resurrects_purged_note(
    reading_home, tmp_path, monkeypatch
):
    home, url, key, cycle = reading_home
    async with paired(tmp_path, monkeypatch, home, url, key) as (a, b, ids):
        doomed = add_note(home, "One confirmation")
        await asyncio.gather(a.poll(), b.poll())
        for device in (a, b):
            assert device.db.get_note_by_id(doomed)
        await asyncio.to_thread(cycle, "snapshot")
        assert group.server_note(home, doomed)["title"] == "One confirmation"
        edit_all(a, ids, "After backup")
        await a.poll()
        check_home(home, ids, "After backup")
        await b.poll()
        check_device(b, ids, "After backup")

        # B misses the entire deletion and learns of it from the recovered home.
        assert a.db.soft_delete_note(doomed, a.db.get_note_by_id(doomed)["version"])
        await a.poll()
        offer = await a.app.server_sync_service.prepare_library_note_purge(
            a.db, doomed, a.trash()[doomed]["version"]
        )
        outcome = await offer.owner.confirm(offer)
        assert outcome["state"] == "accepted"
        assert b.db.get_note_by_id(doomed)
        assert home.get("/api/v1/notes/" + doomed).status_code == 404

        await asyncio.to_thread(cycle, "rollback")
        assert home.get("/api/v1/notes/" + doomed).status_code == 404
        assert group.server_note(home, ids.note)["content"] == "Original"
        assert stress.server_index(home) == {"Recording": ids.media}
        assert home.get(ids.article).raise_for_status().json()["title"] == "Article"
        assert group.prompts.home_prompt(home, ids.prompt)["details"] != "After backup"
        assert (
            group.collections.home_get(home, ids.folder)["record"]["description"]
            != "After backup"
        )
        assert (
            group.workspaces.home_rows(home)["Survey"]["description"] != "After backup"
        )
        assert (
            home.get(chat.CHATS + ids.chat).raise_for_status().json()["title"]
            != "After backup"
        )
        # The selected library is process-global in the app. Keep it distinct
        # in each concurrent poll, including the purge's to_thread cleanup.
        monkeypatch.setattr(
            group.notes.config,
            "get_chachanotes_db_path",
            lambda **kwargs: _profile.get() / "notes.sqlite3",
        )
        monkeypatch.setattr(
            group.notes.config,
            "get_notes_sync_state_db_path",
            lambda: _profile.get() / "tldw_chatbook_notes_sync_state.db",
        )
        rolled = await settle(a, b)
        for device, result in zip((a, b), rolled, strict=True):
            check_device(device, ids, "After backup")
            assert (
                device.db.get_note_by_id(doomed) is None
                and doomed not in device.trash()
            )
            assert all(value is not None for value in result.values())
            for purpose in (
                "prompts-review",
                "personal-collections-review",
                "owned-workspaces-review",
            ):
                [conflict] = await device.lib.run(purpose)
                assert conflict["reason"] == "restored_home"

        receipt = await a.app.server_sync_service.latest_library_note_purge(a.db)
        assert receipt["state"] == "accepted"
        assert {
            row["device_id"]: row["state"] for row in receipt["status"]["peers"]
        } == {group.enrollment(device.device)[0]: "owner_applied" for device in (a, b)}

        await asyncio.to_thread(cycle, "recover")
        assert home.get("/api/v1/notes/" + doomed).status_code == 404
        check_home(home, ids, "After backup")
        await asyncio.gather(a.poll(), b.poll())
        for device in (a, b):
            check_device(device, ids, "After backup")
            assert device.db.get_note_by_id(doomed) is None
            for purpose in (
                "prompts-review",
                "personal-collections-review",
                "owned-workspaces-review",
            ):
                assert await device.lib.run(purpose) == []
        edit_all(b, ids, "Recovered")
        await b.poll()
        check_home(home, ids, "Recovered")
        await a.poll()
        check_device(a, ids, "Recovered")


async def retire_all(b, ids):
    assert b.db.soft_delete_note(ids.note, b.db.get_note_by_id(ids.note)["version"])
    assert b.db.soft_delete_conversation(
        ids.chat, b.db.get_conversation_by_id(ids.chat)["version"]
    )
    b.media.delete_media_item(b.media_id)
    b.change_bookmark(status="archived")
    b.change_folder(ids.folder, archived=True)
    b.editor.delete_prompt(
        ids.prompt, expected_version=b.editor.get_prompt(ids.prompt)["version"]
    )
    with group.sources.local_research(b.device) as local:
        await local.archive_workspace(b.ref)
    b.check_state(ids, True)


@pytest.mark.parametrize("reading_home", ["all_libraries"], indirect=True)
@pytest.mark.timeout(1800)
async def test_same_deletions_on_both_replicas_survive_replay(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    async with paired(tmp_path, monkeypatch, home, url, key) as (a, b, ids):
        # Both owners have pending changes from the same seven base revisions.
        for device in (a, b):
            await retire_all(device, ids)
        for _ in range(2):
            results = await asyncio.gather(a.poll(), b.poll())
            check_retired_home(home, ids)
            assert home.get(chat.CHATS + ids.chat).status_code == 404
            for device, result in zip((a, b), results, strict=True):
                assert all(value is not None for value in result.values())
                device.check_state(ids, True)
                assert device.db.get_conversation_by_id(ids.chat, include_deleted=True)[
                    "deleted"
                ]


@pytest.mark.parametrize("reading_home", ["all_libraries"], indirect=True)
@pytest.mark.timeout(1800)
async def test_offline_deletions_cannot_erase_competing_edits(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    async with paired(tmp_path, monkeypatch, home, url, key) as (a, b, ids):
        # Both start from the same versions. Delay the deleting peer's entire
        # exchange until the home has committed all seven intervening edits.
        edit_all(a, ids, "Concurrent edit")
        await retire_all(b, ids)
        await a.poll()
        check_home(home, ids, "Concurrent edit")
        for _ in range(2):
            result = await b.poll()
            check_home(home, ids, "Concurrent edit")
            b.check_state(ids, True)
            assert b.db.get_conversation_by_id(ids.chat, include_deleted=True)[
                "deleted"
            ]
            assert result["database_notes"].status == "conflict"
            assert "kept for review" in result["chat"]
            assert "Awaiting review 1" in result["media"]
        for purpose in (
            "review",
            "prompts-review",
            "personal-collections-review",
            "owned-workspaces-review",
        ):
            [conflict] = await b.lib.run(purpose)
            assert conflict["record"] != conflict["local"]
        await a.poll()
        check_device(a, ids, "Concurrent edit")
