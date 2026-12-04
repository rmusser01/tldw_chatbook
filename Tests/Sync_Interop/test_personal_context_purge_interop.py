"""Opt-in real HTTP purge proof; no ordinary-sync or native-custody claim."""

from __future__ import annotations

import base64
import io
import json
import os
import secrets
import shutil
import socket
import sqlite3
import subprocess  # nosec B404
import time
from contextlib import AsyncExitStack, ExitStack, closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding
from tldw_profile_core.canonical import canonical_json_bytes

from Tests.Personal_Context.conftest import record_factory as _record_factory
from Tests.Personal_Context.test_purge_bootstrap import installation as _installation
from Tests.Personal_Context.test_purge_cleanup import CONTENT_TABLES, _rows
from tldw_chatbook.MCP.server_target_store import ConfiguredServerTargetStore
from tldw_chatbook.MCP.unified_control_models import ConfiguredServerTarget
from tldw_chatbook.Personal_Context.interview_draft_repository import (
    InterviewDraftRepository,
)
from tldw_chatbook.Personal_Context.key_protector import InMemoryProfileKeyProtector
from tldw_chatbook.Personal_Context.link_key_custody import (
    InMemoryPersonalContextLinkKeyCustodian,
    InMemoryPersonalContextWrappingKeyProvider,
)
from tldw_chatbook.Personal_Context.link_service import (
    PersonalContextLinkService,
    link_custody_operation,
)
from tldw_chatbook.Personal_Context.purge_journal import PurgeJournalVerifier
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextOwner,
    PersonalContextPurgeBinding,
)
from tldw_chatbook.Personal_Context.purge_service import PersonalContextPurgeService
from tldw_chatbook.Personal_Context.repository import PersonalContextRepository
from tldw_chatbook.Personal_Context.service import PersonalContextService
from tldw_chatbook.runtime_policy.bootstrap import RuntimePolicyContext
from tldw_chatbook.runtime_policy.server_capabilities import (
    ActiveServerCapabilityService,
)
from tldw_chatbook.runtime_policy.server_context import RuntimeServerContextProvider
from tldw_chatbook.runtime_policy.server_credentials import (
    SERVER_CREDENTIAL_BEARER_TOKEN,
    InMemoryServerCredentialStore,
)
from tldw_chatbook.runtime_policy.server_event_scope import (
    event_principal_id_from_active_context,
)
from tldw_chatbook.runtime_policy.source_state import RuntimeSourceStateStore
from tldw_chatbook.runtime_policy.types import RuntimeSourceState
from tldw_chatbook.Server_Runtime_Interop.server_runtime_scope_service import (
    ServerRuntimeScopeService,
)
from tldw_chatbook.Server_Runtime_Interop.server_runtime_service import (
    ServerRuntimeService,
)
from tldw_chatbook.Sync_Interop.local_first_sync_service import LocalFirstSyncService
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService

REVISION = "d47a545c4be1d282cab3d0fcb9f64380ace0d0d0"
CURRENT_DEV_BASE = "0ed0e67b424b71da4a9fe4a9a8073f061f517aa3"
pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.loopback_network,
    pytest.mark.bootstrap_profile,
]
record_factory = _record_factory
installation = _installation


def _run(arguments, **options):
    # Fixed local executables/fixture argv, never a shell.
    result = subprocess.run(  # nosec B603
        arguments, check=True, capture_output=True, text=True, timeout=90, **options
    )
    return result.stdout.strip()


def _stop_peer(process):
    try:
        if process.poll() is None:
            try:
                process.stdin.write('{"operation":"stop"}\n')
                process.stdin.flush()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=90)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=30)
    finally:
        process.stdin.close()


def _reference_snapshot(root, git):
    names = _run(
        [git, "ls-files", "--others", "--ignored", "--exclude-standard", "-z"],
        cwd=root,
    ).split("\0")
    return {
        name: (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        for name in names
        if name and (stat := (root / name).stat())
    }


def _wait_json(path, process, *, request_id=None, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail("isolated purge peer exited; inspect its task-owned peer.log")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(0.05)
            continue
        if request_id is None or value.get("request_id") == request_id:
            return value
        time.sleep(0.05)
    pytest.fail("isolated purge peer readiness/control deadline exceeded")


@pytest.fixture(scope="module")
def peer(tmp_path_factory):
    root_setting = os.environ.get("TLDW_PURGE_INTEROP_SERVER_ROOT")
    python_setting = os.environ.get("TLDW_PURGE_INTEROP_SERVER_PYTHON")
    if not root_setting and not python_setting:
        pytest.skip("personal_context_purge_real_peer_not_configured")
    assert root_setting and python_setting, "both purge peer paths are required"
    root = Path(root_setting).resolve(strict=True)
    python = Path(python_setting).absolute()
    assert python.is_file() and os.access(python, os.X_OK)
    git = shutil.which("git")
    docker = shutil.which("docker")
    assert git and docker, "git and Docker are required for the isolated peer"
    candidate_revision = os.environ.get("TLDW_PURGE_INTEROP_SERVER_REVISION")
    assert _run([git, "rev-parse", "HEAD"], cwd=root) == (candidate_revision or REVISION)
    if candidate_revision is not None:
        _run([git, "merge-base", "--is-ancestor", CURRENT_DEV_BASE, candidate_revision], cwd=root)
    assert not _run([git, "status", "--porcelain", "--untracked-files=no"], cwd=root)
    reference_before = _reference_snapshot(root, git)

    def check_reference():
        assert _run([git, "rev-parse", "HEAD"], cwd=root) == (candidate_revision or REVISION)
        assert not _run(
            [git, "status", "--porcelain", "--untracked-files=no"], cwd=root
        )
        assert _reference_snapshot(root, git) == reference_before

    directory = tmp_path_factory.mktemp("purge-http-peer")
    home = directory / "home"
    home.mkdir(mode=0o700)
    empty_env = directory / "empty.env"
    empty_env.touch(mode=0o600)
    empty_config = directory / "config.txt"
    empty_config.touch(mode=0o600)
    pytest_config = directory / "pytest.ini"
    pytest_config.touch(mode=0o600)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        postgres_port = probe.getsockname()[1]
    container = f"tldw-purge-interop-{uuid4().hex}"
    docker_host = os.environ.get("DOCKER_HOST") or _run(
        [docker, "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"]
    )
    assert docker_host.startswith("unix://"), "peer fixture requires local Docker"
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_DATA_HOME": str(home / ".local" / "share"),
        "DOCKER_HOST": docker_host,
        "PYTHONPATH": f"{root}:{root / 'packages/tldw_profile_core/src'}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "TLDW_ENV_FILE": str(empty_env),
        "TLDW_ENV_FILE_EXCLUSIVE": "1",
        "TLDW_CONFIG_FILE": str(empty_config),
        "AUTH_MODE": "multi_user",
        "APP_MODE": "multi",
        "DATABASE_URL": f"postgresql://tldw_user:TestPassword123!@127.0.0.1:{postgres_port}/postgres",
        "TEST_DB_HOST": "127.0.0.1",
        "TEST_DB_PORT": str(postgres_port),
        "TLDW_TEST_POSTGRES_REQUIRED": "1",
        "TLDW_TEST_PG_CONTAINER_NAME": container,
        "TEST_MODE": "true",
        "DEFER_HEAVY_STARTUP": "true",
        "DISABLE_AUTHNZ_SCHEDULER": "1",
        "AUTHNZ_SCHEDULER_DISABLED": "1",
        "WORKFLOWS_SCHEDULER_ENABLED": "false",
        "CHATBOOKS_CORE_WORKER_ENABLED": "false",
        "SHARED_WORKSPACE_CLONE_JOBS_WORKER_ENABLED": "false",
        "JOBS_DB_PATH": str(directory / "jobs.db"),
        "JOBS_AUDIT_DB_PATH": str(directory / "jobs_audit.db"),
        "SYSTEM_LOG_FILE_PATH": str(directory / "system_logs.jsonl"),
        "CIRCUIT_BREAKER_REGISTRY_DB_PATH": str(
            directory / "circuit_breaker_registry.db"
        ),
        "TLDB_DISABLE_FILE_LOGS": "1",
        "REDIS_ENABLED": "false",
        "OTEL_SDK_DISABLED": "true",
        "AUTO_DOWNLOAD_MODELS": "false",
        "USER_DB_BASE_DIR": str(directory / "user_databases"),
        "TLDW_PERSONAL_CONTEXT_MASTER_KEY": base64.b64encode(
            secrets.token_bytes(32)
        ).decode("ascii"),
        "SESSION_ENCRYPTION_KEY": base64.urlsafe_b64encode(
            secrets.token_bytes(32)
        ).decode("ascii"),
        "SYNC_V2_AT_REST_ENCRYPTION_MODE": "managed_storage",
        "SYNC_V2_SERVER_TRUSTED_ENABLED": "true",
        "SYNC_V2_PULL_TOKEN_SIGNING_SECRET": secrets.token_hex(32),
        "SYNC_V2_BLOB_STORE_PATH": str(directory / "sync_blobs"),
        "TLDW_PURGE_INTEROP_CHILD": "1",
        "TLDW_PURGE_INTEROP_CONTROL": str(directory),
    }
    for name in (
        "HOME",
        "TLDW_ENV_FILE",
        "TLDW_CONFIG_FILE",
        "JOBS_DB_PATH",
        "JOBS_AUDIT_DB_PATH",
        "SYSTEM_LOG_FILE_PATH",
        "CIRCUIT_BREAKER_REGISTRY_DB_PATH",
        "USER_DB_BASE_DIR",
        "SYNC_V2_BLOB_STORE_PATH",
    ):
        assert Path(environment[name]).resolve().is_relative_to(directory.resolve())
    # Inspect specs without importing the app or initializing its fixtures.
    provenance = json.loads(
        _run(
            [
                str(python),
                "-c",
                (
                    "import importlib.util,json,sys; "
                    "print(json.dumps({'prefix':sys.prefix, 'sources': "
                    "{n:importlib.util.find_spec(n).origin for n in "
                    "('tldw_Server_API','tldw_profile_core')}}))"
                ),
            ],
            cwd=directory,
            env=environment,
        )
    )
    assert Path(provenance["prefix"]).resolve() == python.parent.parent.resolve()
    assert (python.parent.parent / "pyvenv.cfg").is_file()
    assert provenance["sources"] == {
        "tldw_Server_API": str(root / "tldw_Server_API/__init__.py"),
        "tldw_profile_core": str(
            root / "packages/tldw_profile_core/src/tldw_profile_core/__init__.py"
        ),
    }
    host = Path(__file__).with_name("_personal_context_purge_peer.py")
    with (directory / "peer.log").open("w", encoding="utf-8") as log:
        # Validated virtualenv interpreter and fixed pytest argv.
        process = subprocess.Popen(  # nosec B603
            [
                str(python),
                "-m",
                "pytest",
                "-c",
                str(pytest_config),
                "-o",
                "addopts=",
                "-p",
                "pytest_asyncio.plugin",
                "--asyncio-mode=auto",
                f"--confcutdir={host.parent}",
                f"--basetemp={directory / 'server'}",
                "-q",
                "-s",
                f"{host}::test_serve_peer",
            ],
            cwd=directory,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            # A cold peer runs the full PostgreSQL auth migrations before binding.
            ready = _wait_json(directory / "ready.json", process, timeout=360)
            assert ready["sync_source"] == str(
                root / "tldw_Server_API/app/core/Sync/v2/factory.py"
            )

            def inspect(binding, *, archive=False, relay=False):
                request_id = uuid4().hex
                command = {
                    "operation": "archive" if archive else ("relay" if relay else "inspect"),
                    "request_id": request_id,
                    "user_id": binding.authenticated_principal_id.removeprefix(
                        "jwt-sub:"
                    ),
                    "dataset_id": binding.dataset_id,
                    "device_id": binding.device_id,
                }
                process.stdin.write(json.dumps(command) + "\n")
                process.stdin.flush()
                return _wait_json(
                    directory / "result.json",
                    process,
                    request_id=request_id,
                    timeout=20,
                )

            yield SimpleNamespace(url=ready["url"], inspect=inspect)
        finally:
            with ExitStack() as cleanup:
                cleanup.callback(check_reference)
                cleanup.callback(_run, [docker, "rm", "-f", container], env=environment)
                cleanup.callback(_stop_peer, process)
            assert process.returncode == 0, "peer or original fixture teardown failed"


@pytest_asyncio.fixture
async def linked(peer, installation, record_factory, tmp_path):
    path, registry, keys = installation
    state = registry.state_repository
    async with AsyncExitStack() as cleanup:
        cleanup.callback(state.close)
        credentials = InMemoryServerCredentialStore()
        target_store = ConfiguredServerTargetStore(tmp_path / "targets.json")
        target_store.save_targets(
            [
                ConfiguredServerTarget(
                    "purge-peer", "Purge peer", peer.url, auth_mode="bearer"
                )
            ]
        )
        context = RuntimePolicyContext(
            RuntimeSourceState(
                active_source="server",
                active_server_id="purge-peer",
                server_configured=True,
            ),
            RuntimeSourceStateStore(tmp_path / "runtime.json"),
        )
        provider = RuntimeServerContextProvider(
            runtime_context=context,
            target_store=target_store,
            credential_store=credentials,
            app_config={},
        )
        cleanup.push_async_callback(provider.close_cached_client)
        repository = PersonalContextRepository(path, key_protector=keys)
        cleanup.callback(repository.close)
        profile = PersonalContextService(repository)
        profile.create_profile()
        wrapping = InMemoryPersonalContextWrappingKeyProvider()
        custodian = InMemoryPersonalContextLinkKeyCustodian()
        async with httpx.AsyncClient(
            base_url=peer.url, trust_env=False, timeout=30
        ) as setup:
            denied = await setup.get("/api/v1/sync/capabilities")
            assert denied.status_code in {401, 403}
            username = f"purge-{uuid4().hex[:12]}"
            # Separators prevent random runs forbidden by the server password policy.
            password = "Interop@Test#2026" + "-".join(secrets.token_hex(8))
            registration = await setup.post(
                "/api/v1/auth/register",
                json={
                    "username": username,
                    "email": f"{username}@example.com",
                    "password": password,
                },
            )
            assert registration.status_code == 200, registration.headers.get(
                "X-TLDW-Register-Error"
            )
            login = await setup.post(
                "/api/v1/auth/login",
                data={"username": username, "password": password},
                timeout=120,  # First login can initialize the user's stores.
            )
            assert login.status_code == 200
            token = login.json()["access_token"]
            credentials.set_secret("purge-peer", SERVER_CREDENTIAL_BEARER_TOKEN, token)
            setup.headers["Authorization"] = f"Bearer {token}"
            created = await setup.post("/api/v1/personal-context/manifest", json={})
            assert created.status_code == 201
            manifest = created.json()
            scopes = await setup.get("/api/v1/personal-context/scopes")
            assert scopes.status_code == 200
            record = record_factory(manifest["profile_id"]).model_dump(mode="json")
            seeded = await setup.post(
                "/api/v1/personal-context/records",
                json={
                    "scope_id": scopes.json()["items"][0]["scope_id"],
                    "payload": record["payload"],
                    "controls": record["controls"],
                    "semantic_key": record["semantic_key"],
                },
            )
            assert seeded.status_code == 201
        discovery = await ActiveServerCapabilityService(
            runtime_context=context,
            server_runtime_scope_service=ServerRuntimeScopeService(
                server_service=ServerRuntimeService.from_server_context_provider(
                    provider
                )
            ),
            target_store=target_store,
        ).refresh()
        assert discovery["auth_state"] == "authenticated", discovery["errors"]
        principal = event_principal_id_from_active_context(
            provider.get_active_context()
        )
        assert principal and principal.startswith("jwt-sub:")
        scope = {
            "server_profile_id": "purge-peer",
            "authenticated_principal_id": principal,
        }
        server = ServerSyncService.from_server_context_provider(
            provider, state_repository=state, purge_ack_signer=wrapping.sign_purge_ack,
        )
        link = PersonalContextLinkService(
            personal_context_service=profile,
            server_sync_service=server,
            state_repository=state,
            wrapping_key_provider=wrapping,
            key_custodian=custodian,
            **scope,
            display_name="Purge interoperability device",
        )
        plan = await link.plan()
        assert plan.can_approve and not plan.required_decision_ids
        current = state.get_personal_context_link_state(**scope)
        planned, remote = link._plans[plan.plan_id]
        with link_custody_operation(
            profile,
            state,
            current,
            provisional=True,
            key_custodian=custodian,
            record_key_kind="link_integrity",
        ):
            applied = link._apply_local(current, planned, remote, {})
        with link_custody_operation(
            profile,
            state,
            applied,
            key_custodian=custodian,
            record_key_kind="link_storage",
        ):
            custodian.load_or_create_storage_key(**link._key_binding(applied))
        assert custodian._staged and custodian._storage
        await server.complete_personal_context_link(
            device_id=applied["device_id"],
            dataset_id=applied["dataset_id"],
            bootstrap_cursor=applied["bootstrap_cursor"],
        )
        # Fixture setup, NOT the original failed-convergence path (which retires custody).
        attention = {
            key: value
            for key, value in applied.items()
            if key
            not in {
                "server_profile_id",
                "authenticated_principal_id",
                "state",
                "confirmed_cursor",
                "attention_code",
                "created_at",
                "updated_at",
            }
        }
        state.set_personal_context_link_state(
            **scope,
            **attention,
            state="attention_required",
            confirmed_cursor=None,
            attention_code="reconciliation_runtime_unavailable",
            expected_states=("local_rebaseline_complete",),
        )
        profile.release_first_link_freeze(plan_id=plan.plan_id)
        binding = PersonalContextPurgeBinding(
            owner=PersonalContextOwner(str(path), remote.manifest.profile_id),
            **scope,
            authority_id=remote.authority_id,
            dataset_id=remote.dataset_id,
            device_id=applied["device_id"],
            profile_id=remote.manifest.profile_id,
            integrity_key_id=remote.integrity_key_id,
            key_record_id=remote.key_record_id,
            linked_generation=remote.purge_generation,
        )
        assert profile.get_manifest().profile_id == binding.profile_id
        assert (
            len(
                profile.list_records(
                    scope_ids=tuple(scope.scope_id for scope in remote.scopes)
                )
            )
            == 1
        )
        assert server._capture_purge_context(binding)
        ordinary = state.get_sync_v2_profile_state(**scope, workspace_scope=None)
        state.set_sync_v2_profile_state(
            **scope,
            workspace_scope=None,
            profile_mode=ordinary["profile_mode"],
            device_id=ordinary["device_id"],
            dataset_id=ordinary["dataset_id"],
            dataset_cursors={"sync_v2": remote.sync_transport_cursor},
            capabilities=ordinary["capabilities"],
            dry_run_metadata=ordinary["dry_run_metadata"],
        )
        state.set_remote_pull_cursor(
            source_authority="server",
            **scope,
            workspace_scope=None,
            domain="sync_v2",
            remote_collection=binding.dataset_id,
            cursor=remote.sync_transport_cursor,
        )

        def remote_cursors():
            with closing(
                sqlite3.connect(f"{state.db_path.as_uri()}?mode=ro", uri=True)
            ) as connection:
                return connection.execute(
                    "SELECT * FROM remote_pull_cursors ORDER BY source_scope_key, remote_collection"
                ).fetchall()

        draft_keys = InMemoryProfileKeyProtector()
        drafts = InterviewDraftRepository(
            path.with_name("tldw_chatbook_personal_context_interviews.db"),
            key_protector=draft_keys,
            owner=binding.owner,
            generation=binding.linked_generation,
            lifecycle=registry.lifecycle,
            identity_provider=lambda: (
                profile.get_manifest().profile_id,
                profile.get_manifest().purge_generation,
            ),
        )
        drafts.save(
            "peer-draft",
            {"answer": "fixture draft"},
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
        assert _rows(path)["encrypted_objects"]
        assert drafts.load("peer-draft") is not None
        verifier = PurgeJournalVerifier(
            lifecycle=registry.lifecycle, receipt_protector=registry.receipt_protector
        )
        runtime = LocalFirstSyncService(
            server_service=server, state_repository=state, local_store=None
        )
        runtime.personal_context_service = profile
        coordinator = PersonalContextPurgeService(
            canonical=PersonalContextService(
                PersonalContextRepository.for_server_purge(
                    owner=binding.owner,
                    lifecycle=registry.lifecycle,
                    journal_verifier=verifier,
                )
            ),
            interviews=InterviewDraftRepository.for_server_purge(
                drafts._path,
                key_protector=draft_keys,
                owner=binding.owner,
                lifecycle=registry.lifecycle,
                journal_verifier=verifier,
            ),
            canonical_key_protector=keys,
            link_key_custodians=(custodian,),
            runtime=runtime,
            server_service=server,
            state_repository=state,
            lifecycle=registry.lifecycle,
            journal_verifier=verifier,
            receipt_protector=registry.receipt_protector,
            binding=binding,
        )
        client = provider.build_client()
        requests = []
        delivered = []
        keys.calls.clear()

        def assert_erased():
            rows = _rows(path)
            assert all(not rows[name] for name in CONTENT_TABLES)
            assert repository._keys is None
            with closing(
                sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
            ) as connection:
                assert connection.execute(
                    "SELECT destroyed FROM profile_meta"
                ).fetchone() == (1,)
            with closing(
                sqlite3.connect(f"{drafts._path.as_uri()}?mode=ro", uri=True)
            ) as connection:
                assert not connection.execute(
                    "SELECT 1 FROM interview_drafts"
                ).fetchone()
                assert connection.execute(
                    "SELECT 1 FROM interview_draft_purge_fence"
                ).fetchone()
            with closing(
                sqlite3.connect(f"{state.db_path.as_uri()}?mode=ro", uri=True)
            ) as connection:
                assert not connection.execute(
                    "SELECT 1 FROM sync_v2_local_outbox WHERE domain GLOB 'personal_context.*'"
                ).fetchone()
            assert state.get_personal_context_link_state(**scope) is None
            assert keys.is_empty and draft_keys.is_empty
            assert not custodian._staged and not custodian._storage
            assert not {"create", "replace"}.intersection(keys.calls)
            assert runtime.personal_context_service is None

        def journal():
            sealed = state.get_personal_context_purge_journal(binding=binding)
            return registry.receipt_protector.open(sealed, binding=binding)

        async def observe(request):
            if request.url.path.endswith("/device-acknowledgments"):
                committed = journal()
                assert committed.phase == "keys_removed"
                _assert_receipt_cursor(delivered, committed.receipt)
                assert all(target.deleted for target in committed.custody_targets)
                assert_erased()
            requests.append(
                (
                    request.method,
                    request.url.path,
                    dict(request.url.params),
                    request.content,
                )
            )

        async def observe_response(response):
            if response.request.url.path.endswith("/pull"):
                await response.aread()
                delivered.extend(
                    (envelope["envelope_id"], envelope["server_cursor"])
                    for envelope in response.json()["envelopes"]
                )

        http_client = await client._get_client()
        http_client.event_hooks["request"].append(observe)
        http_client.event_hooks["response"].append(observe_response)
        if os.environ.get("TLDW_PURGE_INTEROP_SERVER_REVISION") is not None:
            marker = f"retained.fixture.{uuid4().hex}"
            retained_record = record_factory(binding.profile_id).model_dump(mode="json")
            retained_record["payload"]["subject"] = marker
            retained_record["semantic_key"]["subject"] = marker
            scopes = await client._request("GET", "/api/v1/personal-context/scopes")
            await client._request(
                "POST", "/api/v1/personal-context/records",
                json_data={
                    "scope_id": scopes["items"][0]["scope_id"],
                    "payload": retained_record["payload"],
                    "controls": retained_record["controls"],
                    "semantic_key": retained_record["semantic_key"],
                },
            )
            assert peer.inspect(binding, relay=True)["retained_profile_payloads"] > 0
        yield SimpleNamespace(
            peer=peer,
            binding=binding,
            scope=scope,
            coordinator=coordinator,
            server=server,
            client=client,
            registry=registry,
            profile=profile,
            keys=keys,
            draft_keys=draft_keys,
            custodian=custodian,
            wrapping=wrapping,
            requests=requests,
            delivered=delivered,
            journal=journal,
            assert_erased=assert_erased,
            remote_cursors=remote_cursors,
            remote_before=remote_cursors(),
            ordinary_before=state.get_sync_v2_profile_state(
                **scope, workspace_scope=None
            ),
        )


async def _purge(case):
    manifest = await case.client._request("GET", "/api/v1/personal-context/manifest")
    identity = {
        "dataset_id": case.binding.dataset_id,
        "device_id": case.binding.device_id,
        "request_id": uuid4().hex,
        "expected_purge_generation": manifest["purge_generation"],
        "expected_manifest_version": manifest["current_version_id"],
        "idempotency_key": uuid4().hex,
    }
    signature = case.wrapping._private_key.sign(
        b"tldw:personal-context:purge:v1\n" + canonical_json_bytes(identity),
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
        hashes.SHA256(),
    )
    result = await case.client._request(
        "POST",
        "/api/v1/sync/personal-context/purge",
        json_data={
            **identity,
            "signature": "rsa-pss-sha256:"
            + base64.urlsafe_b64encode(signature).decode("ascii"),
        },
    )
    assert result["receipt"]["profile_id"] == case.binding.profile_id
    assert result["receipt"]["purge_generation"] == case.binding.linked_generation + 1
    return result["receipt"]


def _assert_receipt_cursor(delivered, receipt):
    assert {
        cursor for identity, cursor in delivered if identity == receipt.envelope_id
    } == {int(receipt.server_cursor)}


def _assert_ack(case):
    journal = case.journal()
    assert journal.phase == "acknowledged"
    _assert_receipt_cursor(case.delivered, journal.receipt)
    stored = case.peer.inspect(case.binding)["acknowledgments"]
    assert set(stored["domain_acks"]) == {"personal_context.purge"}
    ack = stored["domain_acks"]["personal_context.purge"]
    assert ack["through_server_sequence"] == int(journal.receipt.server_cursor)
    assert ack["adapter_version"] == 1
    assert ack["idempotency_key"] == journal.receipt.ack_idempotency_key
    assert stored["version_acks"] == [ack]
    assert not stored["blob_acks"] and not stored["blob_id_acks"]
    assert case.remote_cursors() == case.remote_before
    assert (
        case.registry.state_repository.get_sync_v2_profile_state(
            **case.scope, workspace_scope=None
        )
        == case.ordinary_before
    )


def _assert_server_history(case, *, shredded: bool):
    if os.environ.get("TLDW_PURGE_INTEROP_SERVER_REVISION") is None:
        return
    stored = case.peer.inspect(case.binding)
    assert stored["signed_purge_history_shredded"] is shredded
    if shredded:
        assert stored["retained_profile_payloads"] == 0
    else:
        assert stored["retained_profile_payloads"] > 0


@pytest.mark.parametrize(
    "mutation",
    (
        None,
        "lower-cursor",
        "extra-adapter",
        "transport-cursor",
        "profile-cursor",
        "no-delivery",
    ),
)
async def test_ack_oracle_requires_independent_wire_and_cursor_evidence(mutation):
    """Negative controls for the assertion oracle, not real HTTP qualification."""
    receipt = SimpleNamespace(
        envelope_id="barrier", server_cursor="9", ack_idempotency_key="ack"
    )
    ack = {"through_server_sequence": 9, "adapter_version": 1, "idempotency_key": "ack"}
    stored = {
        "domain_acks": {"personal_context.purge": ack},
        "version_acks": [ack],
        "blob_acks": [],
        "blob_id_acks": [],
    }
    ordinary = {"dataset_cursors": {"sync_v2": "7"}}
    transport = [("dataset", "7")]
    case = SimpleNamespace(
        binding=object(),
        scope={},
        journal=lambda: SimpleNamespace(phase="acknowledged", receipt=receipt),
        peer=SimpleNamespace(inspect=lambda _: {"acknowledgments": stored}),
        registry=SimpleNamespace(
            state_repository=SimpleNamespace(
                get_sync_v2_profile_state=lambda **_: ordinary
            )
        ),
        ordinary_before={"dataset_cursors": {"sync_v2": "7"}},
        remote_before=list(transport),
        remote_cursors=lambda: list(transport),
        delivered=[("barrier", 9)],
    )
    if mutation == "lower-cursor":
        receipt.server_cursor = "8"
        ack["through_server_sequence"] = 8
    elif mutation == "extra-adapter":
        stored["version_acks"].append(ack | {"adapter_version": 2})
    elif mutation == "transport-cursor":
        transport[0] = ("dataset", "8")
    elif mutation == "profile-cursor":
        ordinary["dataset_cursors"]["sync_v2"] = "8"
    elif mutation == "no-delivery":
        case.delivered.clear()
    if mutation is None:
        _assert_ack(case)
    else:
        with pytest.raises(AssertionError):
            _assert_ack(case)


async def test_server_generated_purge_cleanup_ack_round_trip(linked):
    receipt = await _purge(linked)
    _assert_server_history(linked, shredded=False)
    assert linked.peer.inspect(linked.binding)["acknowledgments"]["domain_acks"] == {}
    assert (await linked.coordinator.check_server_deletion()).state == "acknowledged"
    committed = linked.journal().receipt
    assert committed.client_envelope_id == receipt["barrier_envelope_id"]
    assert committed.envelope_id != committed.client_envelope_id
    _assert_ack(linked)
    _assert_server_history(linked, shredded=True)


async def test_archived_dataset_without_activation_delivers_only_purge(linked):
    await _purge(linked)
    stored = linked.peer.inspect(linked.binding, archive=True)
    assert stored["archived"] and stored["ongoing_sync_version"] == 0
    assert (await linked.coordinator.check_server_deletion()).state == "acknowledged"
    pulls = [item for item in linked.requests if item[1].endswith("/pull")]
    assert pulls and all(
        item[2]["domain"] == "personal_context.purge" for item in pulls
    )
    assert all("personal_context_activation_epoch" not in item[2] for item in pulls)
    _assert_ack(linked)
    _assert_server_history(linked, shredded=True)


async def test_duplicate_delivery_and_lost_ack_do_not_recreate_profile(linked):
    await _purge(linked)
    first = await linked.server._pull_v2_personal_context_purge(binding=linked.binding)
    second = await linked.server._pull_v2_personal_context_purge(binding=linked.binding)
    assert first["envelopes"] == second["envelopes"] and len(first["envelopes"]) == 1
    http_client = await linked.client._get_client()

    async def lose_response(response):
        if response.request.url.path.endswith("/device-acknowledgments"):
            await response.aread()
            assert response.status_code == 200
            raise httpx.ReadError(
                "fixture discards committed ACK response", request=response.request
            )

    http_client.event_hooks["response"].append(lose_response)
    assert (await linked.coordinator.check_server_deletion()).state == "retry_required"
    assert linked.journal().phase == "keys_removed"
    assert set(
        linked.peer.inspect(linked.binding)["acknowledgments"]["domain_acks"]
    ) == {"personal_context.purge"}
    http_client.event_hooks["response"].remove(lose_response)
    before = len(linked.requests)
    assert (await linked.coordinator.resume()).state == "acknowledged"
    assert not any(item[1].endswith("/pull") for item in linked.requests[before:])
    acknowledgments = [
        item[3]
        for item in linked.requests
        if item[1].endswith("/device-acknowledgments")
    ]
    assert len(acknowledgments) == 2 and acknowledgments[0] == acknowledgments[1]
    assert (await linked.coordinator.check_server_deletion()).state == "acknowledged"
    linked.assert_erased()
    _assert_ack(linked)
    _assert_server_history(linked, shredded=True)


@pytest.mark.parametrize("wait_failures", [0, 2, 3])
async def test_peer_stop_settles_callbacks_even_after_reap_timeout(wait_failures):
    calls = []
    pipe = io.StringIO()

    def wait(*, timeout):
        calls.append("wait")
        if calls.count("wait") <= wait_failures:
            raise subprocess.TimeoutExpired("owned fixture peer", timeout)

    process = SimpleNamespace(
        stdin=pipe,
        poll=lambda: None,
        wait=wait,
        terminate=lambda: calls.append("terminate"),
        kill=lambda: calls.append("kill"),
    )

    def settle():
        with ExitStack() as cleanup:
            cleanup.callback(calls.append, "remove-owned-container")
            cleanup.callback(_stop_peer, process)

    if wait_failures == 3:
        with pytest.raises(subprocess.TimeoutExpired):
            settle()
    else:
        settle()
    assert pipe.closed and calls[-1] == "remove-owned-container"
    assert ("kill" in calls) == (wait_failures >= 2)


async def test_reference_snapshot_detects_ignored_artifact_changes(tmp_path):
    git = shutil.which("git")
    assert git
    _run([git, "init", "-q", str(tmp_path)])
    (tmp_path / ".gitignore").write_text("Databases/\n", encoding="utf-8")
    (tmp_path / "Databases").mkdir()
    artifact = tmp_path / "Databases/jobs.db"
    artifact.write_bytes(b"before")
    before = _reference_snapshot(tmp_path, git)
    artifact.write_bytes(b"changed")
    assert _reference_snapshot(tmp_path, git) != before
