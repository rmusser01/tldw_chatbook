"""One device and one authenticated home exercising the entire application timer."""

import asyncio
from contextlib import asynccontextmanager, closing
import os
import sqlite3

import httpx
import pytest

from Tests.Sync_Interop import test_automatic_files_live as files
from Tests.Sync_Interop import test_automatic_reading_live as reading
from Tests.Sync_Interop import test_automatic_research_live as research
from Tests.Sync_Interop import test_owned_workspaces_live as workspaces
from Tests.Sync_Interop import test_personal_collections_live as collections
from Tests.Sync_Interop import test_prompt_artifacts_live as prompts
from Tests.Sync_Interop import test_reading_content_live as bookmarks
from Tests.Sync_Interop import test_research_workspace_sources_live as sources
from Tests.Sync_Interop import test_settings_database_notes_companion as notes
from Tests.Sync_Interop import test_workspace_quick_notes_live as quick
from Tests.Sync_Interop.test_settings_binary_companion import settings
from tldw_chatbook.DB.Prompts_DB import PromptsDatabase
from tldw_chatbook.Library.collections_capture_models import (
    CaptureSaveRequest,
    ExternalMediaReference,
    ExternalNoteReference,
)
from tldw_chatbook.Library.personal_collections import PersonalCollections
from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService
from tldw_chatbook.Prompt_Management.prompt_scope_service import (
    build_prompt_scope_service,
)
from tldw_chatbook.Research_Workspace.quick_notes import ResearchNoteSaveRequest
from tldw_chatbook.Sync_Interop.personal_collection_contract import (
    new_member,
    new_record,
)
from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

pytestmark = workspaces.pytestmark
reading_home = workspaces.reading_home
isolated_replica_keys = reading.isolated_replica_keys
PRODUCTS = (
    "database_notes",
    "chat",
    "media",
    "reading",
    "personal_collections",
    "prompts",
    "research",
)


@asynccontextmanager
async def installation(directory, url, key):
    async with reading.installation(directory, url, key) as lib:
        app = lib.device.app
        db = app.prompts_db = PromptsDatabase(
            directory / "prompts.db", client_id=directory.name
        )
        try:
            app.prompt_scope_service = build_prompt_scope_service(
                prompt_db=db,
                app_config=app.app_config,
                policy_enforcer=app.service_policy_enforcer,
                client_provider=app.server_context_provider,
            )
            yield (
                lib,
                PersonalCollections(lib.repo),
                app.prompt_scope_service.local_service,
            )
        finally:
            db.close_connection()


def enrollment(device):
    """All seven approvals must coexist on the same profile, including after restart."""
    action = device.app.reading_bookmark_sync.capture()
    profile = device.app.sync_state_repository.get_sync_v2_profile_state(**action.scope)
    metadata = profile["dry_run_metadata"]
    grants = [metadata["automatic_" + key] for key in PRODUCTS]
    assert len(set(grants)) == len(PRODUCTS) and all(grants)
    return profile["device_id"], profile["dataset_id"], tuple(grants)


async def enroll(lib):
    device = lib.device
    await device.enroll()
    await notes._enable(device, [])
    for selector, label in (
        ("automatic-notes", "Start automatic Notes sync"),
        ("manual-sync-chat", "Enable Chat sync"),
        ("manual-sync-attachments", "Include Chat attachments"),
        ("automatic-chat", "Start automatic Chat sync"),
        ("manual-sync-media", "Enable Media file sync"),
        ("automatic-media", "Start automatic Media sync"),
    ):
        rows = await settings(device, "#settings-" + selector, label, allow_hold=True)
        if selector == "manual-sync-media":
            # Unrelated families can be on hold. Check this consent immediately
            # so a refusal cannot masquerade as a missing button on the next mount.
            assert (
                rows.get("Media file sync") == "Enabled"
                and rows.get("Automatic Media sync") == "Off"
            ), "Media enrollment failed. " + rows.get(
                "Media file sync details", "No verified manual selection."
            )
        elif selector == "automatic-media":
            assert rows.get("Automatic Media sync") == "On", "Media approval missing"
    for purpose in (
        "bookmarks",
        "content",
        "personal-collections",
        "prompts",
        "owned-workspaces",
        "research-workspace-sources",
        "research-workspace-chat",
        "research-workspace-chat-details",
        "research-quick-notes",
        "research-studio",
        "research-studio-files",
    ):
        await research.enable(device, purpose)
    for purpose in (
        "automatic-reading",
        "automatic-personal-collections",
        "automatic-prompts",
        "automatic-research",
    ):
        assert "is on" in await lib.run(purpose)
    return enrollment(device)


async def tick(timer):
    # Wait for the actual deferred worker, including slow transfers under load.
    await asyncio.wait_for(timer.finished.get(), timeout=600)


def server_note(home, uid):
    return home.get("/api/v1/notes/" + uid).raise_for_status().json()


@pytest.mark.parametrize("reading_home", ["all_libraries"], indirect=True)
@pytest.mark.timeout(2700)
async def test_seven_approvals_one_device_offline_reopen_and_replay(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    monkeypatch.setattr(notes, "COMPANION_URL", url)
    desktop = tmp_path / "desktop"
    server_file = b"Original from server\r\n"
    desktop_file = b"Field sample from desktop\n"
    peer_chat = files.remote_message(
        home, [("remote.bin", "application/octet-stream", b"peer\x00")]
    )
    files.server_original(home, "Home file", server_file)
    peer_note = (
        home.post("/api/v1/notes/", json=dict(title="Home note", content="Home text"))
        .raise_for_status()
        .json()["id"]
    )
    peer_item = bookmarks.home_item(home, "Home article", "home")
    home.post(
        f"{bookmarks.NATIVE}/items/{peer_item}/links/note", json={"note_id": peer_note}
    ).raise_for_status()
    peer_folder = (
        home.post(collections.PRODUCT, json={"record": new_record("Home folder")})
        .raise_for_status()
        .json()
    )
    peer_recipe = (
        home.post(prompts.PROMPTS, json=prompts.server_recipe())
        .raise_for_status()
        .json()
    )
    home.put(workspaces.PRODUCT + "/lab", json={"name": "Home lab"}).raise_for_status()

    async with installation(desktop, url, key) as (lib, folders, editor):
        device = lib.device
        db = device.db
        with sources.local_research(device) as local:
            ref = (await local.create_workspace(name="Survey")).ref
            media = sources.create_local_media(
                device, desktop, "field.txt", desktop_file, "Field sample"
            )
            sid = await sources.attach(local, ref, media)
        with quick.local_research(device) as local:
            note = await local.save_note(
                ref,
                ResearchNoteSaveRequest(
                    title="Log", content="Field text", tags=("Coast",)
                ),
            )
        nid = note.note_id
        wid = ref.workspace_id
        media_uuid = device.app.media_db.get_media_by_id(media)["uuid"]
        article = lib.repo.save_capture(
            CaptureSaveRequest(
                lib.repo.authority_key,
                "https://example.org/field",
                title="Field article",
            )
        ).capture
        lib.repo.update_capture(
            article.identity,
            expected_revision=article.revision,
            changes={
                "media_reference": ExternalMediaReference(
                    lib.repo.authority_key, str(media)
                )
            },
        )
        lib.repo.link_note(
            article.identity, ExternalNoteReference(lib.repo.authority_key, nid)
        )
        cid, mid = files.local_message(
            device, [("desktop.png", "image/png", files.PNG)]
        )
        folder = folders.create(
            {
                **new_record("Field folder"),
                "members": [
                    new_member("note", "Log", {"domain": "notes.note", "object": nid}),
                    new_member(
                        "media",
                        "Field sample",
                        {"domain": "media.item", "object": media_uuid},
                    ),
                    new_member(
                        "conversation",
                        "Survey discussion",
                        {"domain": "chat.conversation", "object": cid},
                    ),
                ],
            }
        )
        recipe = editor.create_prompt(prompts.chatbook_recipe())
        workspace_chat = db.add_conversation(
            dict(title="Workspace only", scope_type="workspace", workspace_id=wid)
        )
        db.add_message(
            dict(
                conversation_id=workspace_chat,
                sender="user",
                content="Workspace question",
            )
        )
        store = ResearchStudioStore(device.app.workspace_registry_service)
        name, data = research.files.originals(1)["infographic"]
        store.create(
            wid,
            artifact_type="infographic",
            title="Map",
            content="Coast",
            source_ids=(sid,),
            file_name=name,
            file_bytes=data,
        )
        enrolled = await enroll(lib)
        assert db.get_note_by_id(peer_note) is None
        assert home.get(f"{prompts.PROMPTS}/{recipe['uuid']}").status_code == 404
        timer = reading.TimedReading(device)
        async with timer.run_test():
            await tick(timer)
        assert enrollment(device) == enrolled
        assert server_note(home, nid)["content"] == "Field text"
        assert db.get_note_by_id(peer_note)["content"] == "Home text"
        assert (
            home.get(f"/api/v1/chats/{cid}/messages/{mid}/attachments/0")
            .raise_for_status()
            .content
            == files.PNG
        )
        assert files.local_files(device, peer_chat) == [
            ("remote.bin", "application/octet-stream", b"peer\x00")
        ]
        assert (
            files.library_files(LocalMediaReadingService(device.app.media_db))[
                "Home file"
            ]
            == server_file
        )
        [item] = [
            row
            for row in home.get(bookmarks.NATIVE + "/items")
            .raise_for_status()
            .json()["items"]
            if row["title"] == "Field article"
        ]
        item_path = f"{bookmarks.NATIVE}/items/{item['id']}"
        assert home.get(item_path).raise_for_status().json()["media_uuid"] == media_uuid
        assert [
            row["note_id"]
            for row in bookmarks.children(home, item["id"], "links")["links"]
        ] == [nid]
        remote_article = lib.item("Home article")
        assert [
            row.note_reference.note_id
            for row in lib.repo.list_note_links(remote_article).items
        ] == [peer_note]
        assert collections.home_get(home, folder["id"])["record"] == folder["record"]
        assert folders.get(peer_folder["id"])["record"] == peer_folder["record"]
        for original in (recipe, peer_recipe):
            prompts.assert_native_copies(home, editor, original)
        rows = workspaces.home_rows(home)
        path = f"{workspaces.PRODUCT}/{rows['Survey']['id']}"
        with sources.local_research(device) as local:
            assert "Home lab" in await workspaces.local_rows(local)
        assert sources.originals(home, path + "/sources")[0][0] == desktop_file
        [linked] = home.get(path + "/notes").raise_for_status().json()
        assert linked["canonical_note_id"] == nid and linked["content"] == "Field text"
        [card] = home.get(path + "/artifacts").raise_for_status().json()
        assert (
            home.get(
                f"{path}/artifacts/{card['id']}/file",
                params={"version": card["version"]},
            )
            .raise_for_status()
            .content
            == data
        )
        scope = dict(scope_type="workspace", workspace_id=rows["Survey"]["id"])
        messages = (
            home.get(f"/api/v1/chats/{workspace_chat}/messages", params=scope)
            .raise_for_status()
            .json()["messages"]
        )
        assert [m["content"] for m in messages] == ["Workspace question"]

        # Only the client loses connectivity. Ordinary HTTPS reads on the home remain available.
        calls = []

        async def offline(_transport, request):
            calls.append(request.url.path)
            raise httpx.ConnectError("disconnected", request=request)

        with monkeypatch.context() as patch:
            patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", offline)
            editor.update_prompt(recipe["uuid"], {"details": "Desktop conflict"})
            lib.repo.update_capture(
                remote_article,
                expected_revision=lib.repo.get_detail(remote_article).revision,
                changes={"title": "Read offline"},
            )
            old = folders.get(peer_folder["id"])
            changed = folders.replace(
                old["id"],
                old["revision"],
                {**old["record"], "description": "Offline folder edit"},
            )
            timer = reading.TimedReading(device)
            async with timer.run_test():
                await tick(timer)
        assert calls
        assert collections.home_get(home, old["id"]) == peer_folder
        assert (
            home.get(f"{bookmarks.NATIVE}/items/{peer_item}")
            .raise_for_status()
            .json()["title"]
            == "Home article"
        )

    home.put(
        f"{prompts.PROMPTS}/{recipe['uuid']}",
        json=dict(name=recipe["name"], details="Home conflict"),
    ).raise_for_status()
    home.patch(item_path, json={"title": "Edited at home"}).raise_for_status()
    workspaces.home_edit(home, rows["Survey"], description="Updated while away")
    home.put(path + "/sources/selection", json={"selected_ids": []}).raise_for_status()
    home.put(
        f"/api/v1/notes/{peer_note}",
        headers={"expected-version": str(server_note(home, peer_note)["version"])},
        json={"title": "Home note", "content": "Updated note"},
    ).raise_for_status()

    async with installation(desktop, url, key) as (lib, folders, editor):
        device = lib.device
        assert enrollment(device) == enrolled
        timer = reading.TimedReading(device)
        async with timer.run_test():
            await tick(timer)
            assert device.db.get_note_by_id(peer_note)["content"] == "Updated note"
            assert lib.repo.get_detail(article.identity).title == "Edited at home"
            assert (
                home.get(f"{bookmarks.NATIVE}/items/{peer_item}")
                .raise_for_status()
                .json()["title"]
                == "Read offline"
            )
            accepted = collections.home_get(home, old["id"])
            assert accepted["record"] == changed["record"]
            assert (
                device.app.workspace_registry_service.get_workspace(wid).description
                == "Updated while away"
            )
            assert editor.get_prompt(recipe["uuid"])["details"] == "Desktop conflict"
            assert (
                prompts.home_prompt(home, recipe["uuid"])["details"] == "Home conflict"
            )
            # Only the server changes after recovery. Wait for the next actual interval.
            home.patch(item_path, json={"title": "Interval edit"}).raise_for_status()
            await tick(timer)
        assert lib.repo.get_detail(article.identity).title == "Interval edit"
        assert enrollment(device) == enrolled
        assert collections.home_get(home, old["id"]) == accepted
        assert (
            folders.list_page()["total"]
            == home.get(collections.PRODUCT).raise_for_status().json()["total"]
            == 2
        )
        assert (
            home.get(bookmarks.NATIVE + "/items").raise_for_status().json()["total"]
            == 2
        )
        assert files.local_files(device, peer_chat) == [
            ("remote.bin", "application/octet-stream", b"peer\x00")
        ]
        with sources.local_research(device) as local:
            [received] = (await local.list_sources(ref)).items
            assert received.source_id == sid and not received.selected
        [conflict] = await prompts.exchange(device, review=True)
        assert conflict["local"]["details"] == "Desktop conflict"
        assert conflict["record"]["details"] == "Home conflict"


@pytest.mark.skipif(
    os.environ.get("TLDW_SYNC_SUSTAINED") != "1",
    reason="Opt in to the populated library and four real timer intervals",
)
@pytest.mark.parametrize("reading_home", ["all_libraries"], indirect=True)
@pytest.mark.timeout(2700)
async def test_sustained_background_exchange(reading_home, tmp_path, monkeypatch):
    home, url, key = reading_home
    monkeypatch.setattr(notes, "COMPANION_URL", url)
    rows = [
        home.post(
            prompts.PROMPTS,
            json=dict(
                name=f"Library {i:04d}",
                user_prompt="Explain {{topic}}",
                keywords=["scale"],
            ),
        )
        .raise_for_status()
        .json()
        for i in range(201)
    ]
    rows.sort(key=lambda row: row["uuid"])
    peer_chat = files.remote_message(
        home, [("peer.bin", "application/octet-stream", b"peer")]
    )
    files.server_original(home, "Home file", b"original")
    bookmarks.home_item(home, "Home article", "home")
    async with installation(tmp_path / "desktop", url, key) as (lib, folders, editor):
        device = lib.device
        db = device.db
        nid = db.add_note("Log", "Initial")
        folder = folders.create(new_record("Field folder"))
        with sources.local_research(device) as local:
            ref = (await local.create_workspace(name="Survey")).ref
        recipe = editor.create_prompt(prompts.chatbook_recipe())
        expected = sorted(row["uuid"] for row in [*rows, recipe])
        enrolled = await enroll(lib)

        def versions():
            [path] = (tmp_path / "home" / "users").rglob("user_prompts_v2*.sqlite")
            query = "SELECT uuid, version FROM Prompts ORDER BY uuid"
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
                server = conn.execute(query).fetchall()
            desktop = [
                tuple(row)
                for row in device.app.prompts_db.get_connection().execute(query)
            ]
            assert [uid for uid, _ in desktop] == expected == [uid for uid, _ in server]
            return desktop, server

        timer = reading.TimedReading(device)
        async with timer.run_test():
            await tick(timer)
            versions()
            prompts.assert_native_copies(home, editor, recipe)
            assert server_note(home, nid)["content"] == "Initial"
            assert lib.item("Home article")
            assert (
                collections.home_get(home, folder["id"])["record"] == folder["record"]
            )
            assert files.local_files(device, peer_chat) == [
                ("peer.bin", "application/octet-stream", b"peer")
            ]
            assert (
                files.library_files(LocalMediaReadingService(device.app.media_db))[
                    "Home file"
                ]
                == b"original"
            )

            for index in (0, 100, 200):
                label = f"Round {index}"
                local_edit = editor.update_prompt(
                    rows[index]["uuid"], {"details": label}
                )
                peer = rows[index - 1]
                remote_edit = (
                    home.put(
                        f"{prompts.PROMPTS}/{peer['uuid']}",
                        json=dict(name=peer["name"], details=label),
                    )
                    .raise_for_status()
                    .json()
                )
                db.update_note(
                    nid, {"content": label}, db.get_note_by_id(nid)["version"]
                )
                workspaces.home_edit(
                    home, workspaces.home_rows(home)["Survey"], description=label
                )
                await tick(timer)
                for edit in (local_edit, remote_edit):
                    assert edit["details"] == label
                    prompts.assert_native_copies(home, editor, edit)
                assert server_note(home, nid)["content"] == label
                assert (
                    device.app.workspace_registry_service.get_workspace(
                        ref.workspace_id
                    ).description
                    == label
                )
                previous = versions()

            await tick(timer)
            assert versions() == previous
            assert (
                "sent 0, received 0, held for review 0"
                in device.app.reading_bookmark_sync.last_automatic_prompts[1]
            )
            assert enrollment(device) == enrolled
