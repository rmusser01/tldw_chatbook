"""File-backed native Research and Notes editors sharing an authenticated home."""

import asyncio
from contextlib import contextmanager
from dataclasses import replace
from functools import partial

import pytest

from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
from Tests.Sync_Interop import test_owned_workspaces_live as workspaces
from Tests.Sync_Interop import test_settings_database_notes_companion as database_notes
from Tests.Sync_Interop.test_settings_binary_companion import settings
from Tests.UI.app_factory import set_runtime_source_state
from tldw_chatbook.Research_Workspace.local_adapter import LocalResearchWorkspaceAdapter
from tldw_chatbook.Research_Workspace.quick_notes import (
    ResearchNotePageRequest,
    ResearchNoteSaveRequest,
)
from tldw_chatbook.Research_Workspace.server_adapter import (
    ServerResearchWorkspaceAdapter,
)
from tldw_chatbook.Sync_Interop import notes_purge_sync
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Settings_Modules.reading_sync import _capture, _run

pytestmark = workspaces.pytestmark
reading_home = workspaces.reading_home
PURPOSE = "research-quick-notes"
WORKSPACES = workspaces.PRODUCT


@contextmanager
def local_research(device):
    app = device.app
    previous = app.runtime_policy.state
    set_runtime_source_state(app, replace(previous, active_source="local"))
    try:
        yield LocalResearchWorkspaceAdapter(
            app.workspace_registry_service,
            notes_scope_service=app.notes_scope_service,
            notes_user_id=device.db.client_id,
        )
    finally:
        set_runtime_source_state(app, previous)


async def exchange(device, *, review=False):
    screen = SettingsScreen(device.app)
    action = await asyncio.to_thread(
        _capture, screen, PURPOSE + ("-review" if review else "")
    )
    return await asyncio.to_thread(_run, screen, action)


async def enable(device):
    await device.enroll()
    await workspaces.exchange(device)
    await workspaces.exchange(device)
    await database_notes._enable(device, [])
    await database_notes._run(device)
    await settings(device, "#settings-research-quick-notes", "Research Quick Notes…")


async def local_notes(research, ref):
    return {
        n.title: n
        for n in (await research.list_notes(ref, ResearchNotePageRequest())).items
    }


@pytest.mark.parametrize("reading_home", ["research_quick_notes"], indirect=True)
@pytest.mark.timeout(900)
async def test_populated_quick_notes_edit_both_ways_and_unlink_one_workspace(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    monkeypatch.setattr(
        notes_purge_sync,
        "replica_proof",
        partial(notes_purge_sync.replica_proof, keyring_backend=FakeKeyring()),
    )
    notebook = "Strata"
    remote_ref = f"{WORKSPACES}/home-journal"
    home.put(remote_ref, json={"name": "Home journal"}).raise_for_status()
    old = (
        home.post(
            remote_ref + "/notes",
            json={
                "title": "Legacy log",
                "content": "Before either link",
                "keywords": ["Field"],
            },
        )
        .raise_for_status()
        .json()
    )
    # Identical text was authored independently. First link must retain two Notes.
    async with workspaces.chatbook(tmp_path / "desktop", url, key, monkeypatch) as (
        desktop,
        registry,
        _,
    ):
        with local_research(desktop) as research:
            first = (await research.create_workspace(name=notebook)).ref
            second = (await research.create_workspace(name="Shared notebook")).ref
            original = await research.save_note(
                first,
                ResearchNoteSaveRequest(
                    title="Legacy log", content="Before either link", tags=("Local",)
                ),
            )
            registry.link_membership(
                second.workspace_id,
                item_type="note",
                item_id=original.note_id,
                role="note",
            )
        await enable(desktop)
        # Native server notes predating enrollment receive their own canonical Notes ID.
        await exchange(desktop)
        await database_notes._run(desktop)
        await exchange(desktop)
        assert await exchange(desktop, review=True) == []
        ws = workspaces.home_rows(home)
        first_path = f"{WORKSPACES}/{ws[notebook]['id']}/notes"
        second_path = f"{WORKSPACES}/{ws['Shared notebook']['id']}/notes"

        def rows(path):
            return home.get(path).raise_for_status().json()

        [a], [b], [legacy] = (
            rows(first_path),
            rows(second_path),
            rows(remote_ref + "/notes"),
        )
        assert (
            a["canonical_note_id"]
            == b["canonical_note_id"]
            != legacy["canonical_note_id"]
        )
        assert old["id"] == legacy["id"] and a["id"] != b["id"]
        assert a["content"] == "Before either link"
        with local_research(desktop) as research:
            homeref = (await workspaces.local_rows(research))["Home journal"].ref
            received = (await local_notes(research, homeref))["Legacy log"]
            assert (received.content, received.tags) == (
                "Before either link",
                ("Field",),
            )
            await research.save_note(
                homeref,
                ResearchNoteSaveRequest(
                    note_id=received.note_id,
                    expected_version=received.version,
                    title="Edited on laptop",
                    content="Limestone 🪨",
                    tags=("Marine",),
                ),
            )
        await database_notes._run(desktop)
        await exchange(desktop)
        [edited] = rows(remote_ref + "/notes")
        assert (edited["id"], edited["title"], edited["content"]) == (
            old["id"],
            "Edited on laptop",
            "Limestone 🪨",
        )
        assert "Marine" in edited["keywords_json"]
        [a] = rows(first_path)
        home.put(
            f"{first_path}/{a['id']}",
            json={
                "title": "Edited at home",
                "content": "Retained after unlink",
                "keywords": ["Basalt"],
                "version": a["version"],
            },
        ).raise_for_status()
        await database_notes._run(desktop)
        await exchange(desktop)
        with local_research(desktop) as research:
            on_desktop = (await local_notes(research, first))["Edited at home"]
            assert (on_desktop.note_id, on_desktop.content, on_desktop.tags) == (
                original.note_id,
                "Retained after unlink",
                ("Basalt",),
            )
        [a] = rows(first_path)
        server_research = ServerResearchWorkspaceAdapter(
            desktop.app.server_notes_workspace_service,
            desktop.app.server_context_provider,
        )
        remote_first = (await workspaces.local_rows(server_research))[notebook].ref
        assert await server_research.delete_note(
            remote_first, str(a["id"]), a["version"]
        )
        await exchange(desktop)
        assert rows(first_path) == [] and len(rows(second_path)) == 1
        assert (
            home.get(f"/api/v1/notes/{b['canonical_note_id']}")
            .raise_for_status()
            .json()["content"]
            == "Retained after unlink"
        )
        with local_research(desktop) as research:
            assert await local_notes(research, first) == {}
            assert (await local_notes(research, second))[
                "Edited at home"
            ].note_id == original.note_id

    async with workspaces.chatbook(tmp_path / "peer", url, key, monkeypatch) as (
        peer,
        _,
        _,
    ):
        await enable(peer)
        await exchange(peer)
        assert await exchange(peer, review=True) == []
    async with workspaces.chatbook(tmp_path / "peer", url, key, monkeypatch) as (
        peer,
        _,
        _,
    ):
        with local_research(peer) as research:
            work = await workspaces.local_rows(research)
            assert await local_notes(research, work[notebook].ref) == {}
            received = (await local_notes(research, work["Shared notebook"].ref))[
                "Edited at home"
            ]
            assert (received.content, received.tags) == (
                "Retained after unlink",
                ("Basalt",),
            )
