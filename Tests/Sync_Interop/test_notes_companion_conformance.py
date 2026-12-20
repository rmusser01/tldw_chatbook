"""Run with Chatbook's pytest and both TLDW_SYNC_SERVER_ROOT and TLDW_SYNC_SERVER_PYTHON.

ROOT is a companion checkout, PYTHON its installed virtualenv interpreter. The
server uses an in-process FastAPI transport, isolated config, and temporary
SQLite databases. Two clients use M1 verification stores and persistent heads.
A third client applies the complete stream to its product Notes database.
"""

import asyncio
from contextlib import closing
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import subprocess  # nosec B404
from threading import Lock
from uuid import uuid4

import httpx
import pytest

from tldw_chatbook.Sync_Interop.envelope_applier import SyncEnvelopeApplier
from tldw_chatbook.Sync_Interop.envelope_builder import SyncEnvelopeBuilder
from tldw_chatbook.Sync_Interop.notes_local_store import InMemoryNotesStore
from tldw_chatbook.Sync_Interop.notes_m1_flow import NotesM1SyncFlow
from tldw_chatbook.Sync_Interop.notes_mirror import NotesMirror
from tldw_chatbook.tldw_api import (
    TLDWAPIClient,
    SyncV2ProfileBootstrapRequest,
    SyncV2PushRequest,
)
from tldw_chatbook.tldw_api.exceptions import _raise_api_error_from


class CompanionClient(TLDWAPIClient):
    """Transport the SDK's actual HTTP method, path, query, and body to TestClient."""

    def __init__(self, root: Path, python: Path, storage: Path):
        self.root = root
        self.python = python
        self.storage = storage

    def server_environment(self) -> dict[str, str]:
        # Keep real credentials, dotenv/config selectors, and live data out of the child.
        env = {
            key: os.environ[key]
            for key in ("PATH", "SystemRoot", "WINDIR")
            if key in os.environ
        }
        env.update(
            HOME=str(self.storage),
            PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
            USERPROFILE=str(self.storage),
            XDG_CONFIG_HOME=str(self.storage),
            XDG_CACHE_HOME=str(self.storage),
            XDG_DATA_HOME=str(self.storage),
            APPDATA=str(self.storage),
            LOCALAPPDATA=str(self.storage),
            PYTHONPATH=os.pathsep.join(
                (str(self.root), str(self.root / "packages/tldw_profile_core/src"))
            ),
            TLDW_CONFIG_FILE=str(self.storage / "config.txt"),
            TLDW_ENV_FILE=str(self.storage / "empty.env"),
            TLDW_ENV_FILE_EXCLUSIVE="1",
            USER_DB_BASE_DIR=str(self.storage / "users"),
            SYNC_V2_SQLITE_PATH=str(self.storage / "sync.db"),
            MONITORING_ALERTS_DB=str(self.storage / "monitoring-alerts.db"),
            MONITORING_WATCHLISTS_FILE=str(self.storage / "monitoring-watchlists.json"),
            DATABASE_URL="sqlite:///" + str(self.storage / "auth.db"),
            AUTH_MODE="single_user",
            TLDW_TEST_MODE="1",
            OTEL_SDK_DISABLED="true",
            SINGLE_USER_API_KEY="test-companion-synthetic-credential",
        )
        return env

    def request_wire(self, command: dict) -> dict:
        # Only the opted-in interpreter executes this fixed test module. Request data travels through stdin.
        result = subprocess.run(  # nosec B603
            [
                str(self.python),
                "-B",
                str(Path(__file__).with_name("notes_companion_server.py").resolve()),
            ],
            input=json.dumps(command),
            capture_output=True,
            text=True,
            cwd=self.storage,
            env=self.server_environment(),
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip(), result.stderr
        return json.loads(result.stdout)

    def request_server(
        self, command: dict, *, expected_status: int | None = 200
    ) -> dict:
        response = self.request_wire(command)
        if expected_status is None:
            return response
        if "status" in response:
            assert response["status"] == expected_status, response
            return response["body"]
        return response

    async def _request(
        self, method, endpoint, *, params=None, json_data=None, headers=None
    ):
        wire = await asyncio.to_thread(
            self.request_server,
            {
                "method": method,
                "url": endpoint,
                "params": params,
                "json": json_data,
                "headers": headers,
            },
            expected_status=None,
        )
        response = httpx.Response(
            wire["status"],
            json=wire["body"],
            request=httpx.Request(method, "http://companion.test" + endpoint),
        )
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            _raise_api_error_from(error)
        return wire["body"]


def _read_product(storage: Path, note: str) -> dict:
    with closing(sqlite3.connect(storage / "notes.db")) as db:
        db.row_factory = sqlite3.Row
        row = db.execute(
            "SELECT title, content, conversation_id, message_id, version, deleted FROM notes WHERE id = ?",
            (note,),
        ).fetchone()
    return dict(row)


def _restart_replay(root: Path, python: Path, storage: Path) -> None:
    """Exercise the real acknowledgement path with a reopened mirror and original request."""
    client = CompanionClient(root, python, storage)
    saved = SyncV2PushRequest.model_validate_json(
        (storage / "original.json").read_text()
    )
    with closing(NotesMirror(storage / "A.sqlite")) as mirror:
        before = mirror.get(saved.dataset_id, saved.envelopes[0].object_id)
        assert (before.object_revision, before.server_cursor) == (4, 4)
        flow = NotesM1SyncFlow(
            client=client,
            builder=None,
            mirror=mirror,
            local_store=InMemoryNotesStore(),
            dataset_id=saved.dataset_id,
            device_id=saved.device_id,
        )
        summary = asyncio.run(flow.push(saved.envelopes))
        assert summary["accepted"] + summary["idempotent"] == 1
        assert summary["next_cursor"] == "1" and summary["mirror_errors"] == 0
        assert mirror.get(saved.dataset_id, saved.envelopes[0].object_id) == before


def companion_installation(tmp_path: Path) -> CompanionClient:
    """Select the paired checkout and prepare its private data directory."""
    root_var = os.getenv("TLDW_SYNC_SERVER_ROOT")
    python_var = os.getenv("TLDW_SYNC_SERVER_PYTHON")
    if not root_var and not python_var:
        pytest.skip(
            "Set TLDW_SYNC_SERVER_ROOT and TLDW_SYNC_SERVER_PYTHON to run the companion Notes test"
        )
    assert root_var and python_var, "Set both companion checkout and Python interpreter"
    root = Path(root_var).expanduser().resolve()
    python = (
        Path(python_var).expanduser().absolute()
    )  # Preserve the venv's executable symlink.
    router = root / "tldw_Server_API/app/api/v1/endpoints/sync"
    assert router.with_suffix(".py").is_file() or (router / "__init__.py").is_file(), (
        f"Missing Sync router in {router.parent}"
    )
    assert python.is_file()
    (tmp_path / "empty.env").touch()
    (tmp_path / "config.txt").touch()
    return CompanionClient(root, python, tmp_path)


@pytest.fixture
def companion_client(tmp_path, monkeypatch):
    # Keep imports warm. The server dispatch still opens and closes the product
    # owners per request, including after a test restores their files.
    client = companion_installation(tmp_path)
    lock = Lock()
    with (
        (tmp_path / "companion.log").open("w+") as diagnostics,
        subprocess.Popen(  # nosec B603
            [
                str(client.python),
                "-B",
                str(Path(__file__).with_name("notes_companion_server.py")),
                "--session",
            ],
            cwd=tmp_path,
            env=client.server_environment(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=diagnostics,
        ) as server,
    ):

        def exchange(command):
            with lock:
                server.stdin.write(json.dumps(command) + "\n")
                server.stdin.flush()
                line = server.stdout.readline()
                if not line:
                    diagnostics.seek(0)
                    pytest.fail(diagnostics.read()[-6000:])
                return json.loads(line)

        monkeypatch.setattr(client, "request_wire", exchange)
        try:
            yield client
        finally:
            server.stdin.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_two_device_notes_against_companion(tmp_path, companion_client):
    client = companion_client
    links = client.request_server({"seed_links": True})
    assert all(links.values())

    async def device(name, mirror):
        profile = await client.bootstrap_sync_v2_profile(
            SyncV2ProfileBootstrapRequest(
                device_name=name,
                client_profile_id="test-" + name,
                requested_domains=["notes.note"],
            )
        )
        builder = SyncEnvelopeBuilder(
            dataset_id=profile.active_dataset_id,
            device_id=profile.device.device_id,
            dataset_key=b"T" * 32,
            notes_mirror=mirror,
        )
        store = InMemoryNotesStore()
        applier = SyncEnvelopeApplier(
            local_store=store, notes_mirror=mirror, dataset_id=builder.dataset_id
        )
        flow = NotesM1SyncFlow(
            client=client,
            builder=builder,
            mirror=mirror,
            local_store=store,
            dataset_id=builder.dataset_id,
            device_id=builder.device_id,
        )
        return builder, flow, applier, store

    note = str(uuid4())
    original = {
        "title": "  café & <one>  ",
        "content": "# 本文\n\n\t<x> & **café**  \n",
        **links,
    }
    edited = {**original, "content": "\n\n > Δ **B** & <i>\n\tline  \n"}

    async def publish(flow, envelope, revision, payload, deleted=False):
        summary = await flow.push([envelope])
        assert summary["accepted"] == 1 and summary["mirror_errors"] == 0, summary
        assert _read_product(tmp_path, note) == {
            **payload,
            "version": revision,
            "deleted": int(deleted),
        }

    async def receive(builder, applier, store, cursor, payload, deleted=False):
        response = await client.pull_sync_v2_envelopes(
            dataset_id=builder.dataset_id,
            device_id=builder.device_id,
            cursor=str(cursor),
            domains=["notes.note"],
        )
        [envelope] = response.envelopes
        assert envelope.object_revision == cursor + 1
        if not deleted:
            assert envelope.payload == payload
        assert applier.apply(envelope)["status"] == "applied"
        assert applier.apply(envelope)["status"] == "noop"
        assert store.get(note) == {**payload, "deleted": deleted}
        assert response.next_cursor == str(cursor + 1)

    with (
        closing(NotesMirror(tmp_path / "A.sqlite")) as mirror_a,
        closing(NotesMirror(tmp_path / "B.sqlite")) as mirror_b,
    ):
        a, flow_a, apply_a, store_a = await device("A", mirror_a)
        b, flow_b, apply_b, store_b = await device("B", mirror_b)
        assert a.dataset_id == b.dataset_id and a.device_id != b.device_id
        create = a.build_notes_note_upsert(note_id=note, **original)
        await publish(flow_a, create, 1, original)
        (tmp_path / "original.json").write_text(
            SyncV2PushRequest(
                dataset_id=a.dataset_id, device_id=a.device_id, envelopes=[create]
            ).model_dump_json()
        )
        await receive(b, apply_b, store_b, 0, original)
        stale = b.build_notes_note_upsert(
            note_id=note, **{**original, "content": "Offline edit"}
        )
        store_b.upsert_note(note, edited, object_revision=2)
        await publish(
            flow_b, b.build_notes_note_upsert(note_id=note, **edited), 2, edited
        )
        await receive(a, apply_a, store_a, 1, edited)
        await publish(
            flow_a, a.build_notes_note_tombstone(note_id=note), 3, edited, deleted=True
        )
        await receive(b, apply_b, store_b, 2, edited, deleted=True)
        await publish(
            flow_b,
            b.build_notes_note_upsert(note_id=note, restore_intent=True, **edited),
            4,
            edited,
        )
        await receive(a, apply_a, store_a, 3, edited)
        stale.client_sequence = 3
        conflict = await client.push_sync_v2_envelopes(
            SyncV2PushRequest(
                dataset_id=b.dataset_id, device_id=b.device_id, envelopes=[stale]
            )
        )
        [review] = conflict.conflicts
        assert review.entity_id == note and review.server_sequence == 5

    process = multiprocessing.get_context("spawn").Process(
        target=_restart_replay, args=(client.root, client.python, tmp_path)
    )
    process.start()
    try:
        process.join(timeout=90)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=10)
        process.close()
    assert _read_product(tmp_path, note) == {**edited, "version": 4, "deleted": 0}

    # An ordinary server user edits the product through Notes, independently of /sync/push.
    server_edit = {
        **edited,
        "content": "Server editor [link](https://example.test) & <exact>.",
    }
    client.request_server(
        {
            "method": "PUT",
            "url": f"/api/v1/notes/{note}",
            "headers": {"expected-version": "4"},
            "json": {"content": server_edit["content"]},
        }
    )
    assert _read_product(tmp_path, note) == {**server_edit, "version": 5, "deleted": 0}
    fresh = await client.bootstrap_sync_v2_profile(
        SyncV2ProfileBootstrapRequest(
            device_name="C",
            client_profile_id="test-C",
            requested_domains=["notes.note"],
        )
    )
    history = await client.pull_sync_v2_envelopes(
        dataset_id=fresh.active_dataset_id,
        device_id=fresh.device.device_id,
        domains=["notes.note"],
        cursor="0",
    )
    _verify_new_replica(
        tmp_path, note, history.envelopes, server_edit, fresh.active_dataset_id
    )


def _verify_new_replica(storage, note, envelopes, expected, dataset_id):
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository

    scope = ("companion", "101", dataset_id)

    def owns_fixture_links(cursor, candidate_scope, conversation_id, message_id):
        return (
            cursor.connection.in_transaction
            and candidate_scope == scope
            and (conversation_id, message_id)
            == (expected["conversation_id"], expected["message_id"])
        )

    db = CharactersRAGDB(storage / "C.sqlite", client_id="device-c")
    try:
        replica = NotesReplicaRepository(
            db,
            server_profile_id=scope[0],
            authenticated_principal_id=scope[1],
            dataset_id=dataset_id,
            dependencies_present=owns_fixture_links,
        )
        applier = SyncEnvelopeApplier(local_store=replica, dataset_id=dataset_id)
        assert [event.object_revision for event in envelopes] == [1, 2, 3, 4, 5]
        for event in envelopes:
            assert applier.apply(event)["status"] == "applied"
        db.close_connection()
        for event in envelopes:
            assert applier.apply(event)["status"] == "noop"
        row = db.get_note_by_id(note)
        assert {key: row[key] for key in expected} == expected
        assert row["version"] == 5
    finally:
        db.close_connection()


@pytest.mark.parametrize("router", ["sync.py", "sync/__init__.py", None])
def test_companion_router_layouts(tmp_path, monkeypatch, router):
    """Both supported Sync API layouts work, but an empty package is invalid."""
    import sys

    root = tmp_path / "server"
    endpoints = root / "tldw_Server_API/app/api/v1/endpoints"
    (endpoints / "sync").mkdir(parents=True)
    monkeypatch.setenv("TLDW_SYNC_SERVER_ROOT", str(root))
    monkeypatch.setenv("TLDW_SYNC_SERVER_PYTHON", sys.executable)
    if router is None:
        with pytest.raises(AssertionError, match="Sync router"):
            companion_installation(tmp_path)
        return
    (endpoints / router).touch()
    assert companion_installation(tmp_path).root == root.resolve()
