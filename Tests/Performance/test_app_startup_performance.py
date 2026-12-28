"""Performance guardrails for startup and import-time behavior."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from Tests.app_module_patches import set_app_global

REPO_ROOT = Path(__file__).resolve().parents[2]


async def _wait_until(
    condition,
    *,
    timeout_seconds: float = 3.0,
    interval_seconds: float = 0.05,
) -> None:
    """Wait for a test-app condition without sleeping the host process."""

    deadline = asyncio.get_running_loop().time() + timeout_seconds
    while asyncio.get_running_loop().time() < deadline:
        if condition():
            return
        await asyncio.sleep(interval_seconds)
    if condition():
        return
    raise AssertionError(f"condition was not met within {timeout_seconds:.1f}s")


def _run_isolated_python(
    tmp_path: Path,
    code: str,
    *,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a Python snippet with isolated Chatbook config/data directories."""

    data_home = tmp_path / "data"
    config_home = tmp_path / "config"
    home = tmp_path / "home"
    for path in (data_home, config_home, home):
        path.mkdir(parents=True, exist_ok=True)

    env = {
        **os.environ,
        "TLDW_TEST_MODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "XDG_DATA_HOME": str(data_home),
        "XDG_CONFIG_HOME": str(config_home),
        "HOME": str(home),
        "PYTHONPATH": os.pathsep.join(
            (str(REPO_ROOT), str(REPO_ROOT / "packages/tldw_profile_core/src"))
        ),
    }
    env.pop("PYTEST_CURRENT_TEST", None)
    if extra_env:
        env.update(extra_env)

    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )


def test_response_rule_draft_schema_loads_only_for_learning(tmp_path: Path) -> None:
    """An ordinary rule runtime needs no helper draft schema until a draft arrives."""
    result = _run_isolated_python(
        tmp_path,
        """
        import asyncio
        import json

        from pydantic import BaseModel
        from tldw_chatbook.Chat.response_rules.runtime import ResponseRuleRuntime

        def draft_schemas():
            fields = {"candidate", "synthetic_violation", "synthetic_correction", "synthetic_acceptable"}
            return [
                cls.__name__ for cls in BaseModel.__subclasses__()
                if cls.__module__.startswith("tldw_chatbook.Chat.response_rules.")
                and set(cls.model_fields) == fields
            ]

        at_start = draft_schemas()
        from Tests.Chat.test_response_rules_builder import learn
        learned, _, _ = asyncio.run(learn())
        print(json.dumps([at_start, draft_schemas(), learned.reason]))
        """,
        extra_env={"PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring"},
    )

    assert result.returncode == 0, result.stderr
    at_start, after_learning, reason = json.loads(
        result.stdout.strip().splitlines()[-1]
    )
    assert at_start == []
    assert len(after_learning) == 1
    assert reason == "tested"


def test_optional_deps_import_does_not_eagerly_check_embeddings(tmp_path: Path) -> None:
    """Importing optional_deps should not import heavyweight embeddings packages."""

    result = _run_isolated_python(
        tmp_path,
        """
        import json
        import sys

        import tldw_chatbook.Utils.optional_deps  # noqa: F401

        guards = ("torch", "transformers", "chromadb", "sentence_transformers")
        print(json.dumps({"loaded": [name for name in guards if name in sys.modules]}))
        """,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["loaded"] == []
    assert "Checking embeddings dependencies early" not in result.stderr


def test_optional_deps_eager_env_still_initializes_dependency_checks(
    tmp_path: Path,
) -> None:
    """Explicit eager dependency mode should still run dependency initialization."""

    result = _run_isolated_python(
        tmp_path,
        """
        import json

        import tldw_chatbook.Utils.optional_deps as optional_deps

        print(json.dumps({"initialized": optional_deps._initialized}))
        """,
        extra_env={"TLDW_EAGER_DEPENDENCY_CHECK": "true"},
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["initialized"] is True
    assert (
        "Eager dependency checking enabled via TLDW_EAGER_DEPENDENCY_CHECK"
        in result.stderr
    )


def test_app_import_does_not_load_legacy_feature_windows(tmp_path: Path) -> None:
    """Plain app import should not load heavy destination/legacy windows."""

    result = _run_isolated_python(
        tmp_path,
        """
        import json
        import sys

        import tldw_chatbook.app  # noqa: F401

        guards = (
            "tldw_chatbook.UI.STTS_Window",
            "tldw_chatbook.UI.Splash_Screens.classic.glitch_reveal",
            "tldw_chatbook.UI.Splash_Screens.tech.code_scroll",
        )
        print(json.dumps({"loaded": [name for name in guards if name in sys.modules]}))
        """,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["loaded"] == []


def test_mcp_connection_health_import_keeps_native_cleanup_deferred(
    tmp_path: Path,
) -> None:
    """Ordinary MCP session checks keep native plugin root custody deferred."""
    result = _run_isolated_python(
        tmp_path,
        """
        import sys
        from types import SimpleNamespace
        from Tests import network_guard, real_profile_guard

        network_guard.install()
        real_profile_guard.install()
        assert "tldw_chatbook.MCP.connection_ownership" not in sys.modules
        from tldw_chatbook.MCP.connection_ownership import ConnectionOwnership

        assert not ConnectionOwnership._session_unavailable(SimpleNamespace())
        assert ConnectionOwnership._session_unavailable(SimpleNamespace(_closed=True))
        assert "tldw_chatbook.Plugins.data_cleanup" not in sys.modules
        """,
    )

    assert result.returncode == 0, result.stderr


def test_tool_pack_facade_export_is_lazy(tmp_path: Path) -> None:
    """Package symbols must not pull service owners in until first access."""

    result = _run_isolated_python(
        tmp_path,
        """
        import json
        import sys

        import tldw_chatbook.Tool_Packs as tool_packs

        before = "tldw_chatbook.Tool_Packs.service" in sys.modules
        facade = tool_packs.ToolPackService
        after = "tldw_chatbook.Tool_Packs.service" in sys.modules
        print(json.dumps({"before": before, "after": after, "name": facade.__name__}))
        """,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "before": False,
        "after": True,
        "name": "ToolPackService",
    }


@pytest.mark.parametrize(
    ("barrier_failure", "barrier_error"),
    [
        (None, None),
        ("root", "os_error"),
        ("parent", "os_error"),
        ("root", "value_error"),
        ("parent", "value_error"),
    ],
)
def test_tool_pack_implementation_imports_only_in_deferred_worker(
    tmp_path: Path,
    barrier_failure: str | None,
    barrier_error: str | None,
) -> None:
    """App import stays cheap; the post-ready worker owns composition and I/O."""

    result = _run_isolated_python(
        tmp_path,
        """
        import json
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        import tldw_chatbook.app as app_module
        from tldw_chatbook.MCP.permission_store import MCPPermissionStore
        from tldw_chatbook.Workspaces.registry_service import DeferredWorkspaceToolProfileGuard

        guarded = (
            "tldw_chatbook.Tool_Packs.service",
            "tldw_chatbook.Tool_Packs.export",
            "tldw_chatbook.Tool_Packs.publication",
            "tldw_chatbook.Tool_Packs.importer",
            "tldw_chatbook.Tool_Packs.activation",
            "tldw_chatbook.Tool_Packs.receipt_store",
            "tldw_chatbook.Tool_Packs.removal",
        )
        before = [name for name in guarded if name in sys.modules]
        root = Path(__import__("os").environ["XDG_DATA_HOME"])
        # TASK-33011: the tool-pack composition moved to app_service_wiring.
        import tldw_chatbook.app_service_wiring as wiring_module
        environment = __import__("os").environ
        barrier_failure = environment["TOOL_PACK_TEST_BARRIER"] or None
        barrier_error = environment["TOOL_PACK_TEST_BARRIER_ERROR"] or None
        receipt_root = root / "tool_pack_receipts"
        failed_path = {"root": receipt_root, "parent": root}.get(barrier_failure)
        directory_syncs = []
        completed_syncs = []
        injected_failures = []
        root_resolutions = []

        def receipt_data_root():
            root_resolutions.append(str(root))
            # The real worker imported this owner before resolving its root.
            receipt_module = sys.modules["tldw_chatbook.Tool_Packs.receipt_store"]
            store = receipt_module.ToolPackReceiptStore
            real_sync = store._fsync_directory

            def sync_directory(path):
                directory_syncs.append(str(path))
                if path == failed_path:
                    injected_failures.append(str(path))
                    if barrier_error == "value_error":
                        raise ValueError("windows_path_too_long")
                    raise OSError("controlled_receipt_directory_barrier")
                real_sync(path)
                completed_syncs.append(str(path))

            store._fsync_directory = staticmethod(sync_directory)
            return root

        wiring_module.get_user_data_dir = receipt_data_root

        class Registry:
            def __init__(self, guard): self.guard = guard
            def list_workspaces(self, *, include_archived=False): return ()
            def get_workspace(self, workspace_id): return None
            def attach_tool_profile_guard(self, guard): self.guard = guard
            @property
            def tool_profile_guard(self): return self.guard

        bootstrap = DeferredWorkspaceToolProfileGuard()
        registry = Registry(bootstrap)
        fake = SimpleNamespace(
            unified_mcp_service=SimpleNamespace(
                permission_store=MCPPermissionStore(root / "permissions.json")
            ),
            local_mcp_control_service=object(),
            workspace_registry_service=registry,
            _tool_pack_guard_bootstrap=bootstrap,
            tool_pack_service=None,
            tool_pack_service_unavailable_reason="starting",
            tool_pack_receipt_reconciliation_unavailable_reason="not_run",
        )
        fake.call_from_thread = lambda callback, *args: callback(*args)
        fake._mark_tool_pack_service_unavailable = lambda category: (
            app_module.TldwCli._mark_tool_pack_service_unavailable(fake, category)
        )
        fake._attach_tool_pack_service = lambda service, owner, guard_bootstrap: (
            app_module.TldwCli._attach_tool_pack_service(
                fake, service, owner, guard_bootstrap
            )
        )
        fake._record_tool_pack_receipt_reconciliation = lambda service, category: (
            app_module.TldwCli._record_tool_pack_receipt_reconciliation(
                fake, service, category
            )
        )

        app_module.TldwCli._compose_tool_pack_service_off_thread(fake)
        after = [name for name in guarded if name in sys.modules]
        print(json.dumps({
            "before": before,
            "after": after,
            "attached": fake.tool_pack_service is not None and registry.guard is not None,
            "root": (
                str(fake.tool_pack_service.receipt_root)
                if fake.tool_pack_service is not None else None
            ),
            "unavailable_reason": fake.tool_pack_service_unavailable_reason,
            "reconciliation_reason": fake.tool_pack_receipt_reconciliation_unavailable_reason,
            "guard_active": bootstrap.active_guard is not None,
            "guard_unchanged": registry.guard is bootstrap,
            "directory_syncs": directory_syncs,
            "completed_syncs": completed_syncs,
            "injected_failures": injected_failures,
            "root_resolutions": root_resolutions,
        }))
        """,
        extra_env={
            "TOOL_PACK_TEST_BARRIER": barrier_failure or "",
            "TOOL_PACK_TEST_BARRIER_ERROR": barrier_error or "",
        },
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["before"] == []
    assert payload["after"] == [
        "tldw_chatbook.Tool_Packs.service",
        "tldw_chatbook.Tool_Packs.export",
        "tldw_chatbook.Tool_Packs.publication",
        "tldw_chatbook.Tool_Packs.importer",
        "tldw_chatbook.Tool_Packs.activation",
        "tldw_chatbook.Tool_Packs.receipt_store",
        "tldw_chatbook.Tool_Packs.removal",
    ]
    receipt_root = tmp_path / "data" / "tool_pack_receipts"
    expected_syncs = [str(receipt_root)]
    if barrier_failure != "root":
        expected_syncs.append(str(receipt_root.parent))
    assert payload["directory_syncs"] == expected_syncs
    assert payload["completed_syncs"] == (
        expected_syncs[:-1] if barrier_failure is not None else expected_syncs
    )
    assert payload["root_resolutions"] == [str(receipt_root.parent)]
    failed_path = {"root": receipt_root, "parent": receipt_root.parent}.get(
        barrier_failure
    )
    assert payload["injected_failures"] == (
        [str(failed_path)] if barrier_failure is not None else []
    )
    if barrier_failure is not None:
        # Every mandatory root/parent barrier refusal must prevent activation.
        assert payload["attached"] is False
        assert payload["root"] is None
        assert payload["unavailable_reason"] == "composition_unavailable"
        assert payload["reconciliation_reason"] == "not_run"
        assert payload["guard_active"] is False
        assert payload["guard_unchanged"] is True
        return
    assert payload["attached"] is True
    assert payload["root"] == str(tmp_path / "data" / "tool_pack_receipts")
    assert payload["unavailable_reason"] is None
    assert payload["reconciliation_reason"] is None
    assert payload["guard_active"] is True
    assert payload["guard_unchanged"] is True


@pytest.mark.parametrize(("enabled", "expected_tasks"), [(False, 0), (True, 1)])
def test_citation_artifact_reconciliation_is_deferred_and_policy_gated(
    enabled: bool,
    expected_tasks: int,
) -> None:
    """Ownership recovery starts after readiness and only under the write switch."""

    from tldw_chatbook.app import TldwCli

    scheduled: list[tuple[object, str]] = []

    def capture(coroutine, *, name: str):
        scheduled.append((coroutine, name))
        coroutine.close()

    async def reconcile() -> None:
        return None

    # A `Mock(spec=TldwCli)` rather than a hand-listed `SimpleNamespace`
    # (TASK-21566). The namespace had to name every attribute the method
    # touches, so each time deferred startup grew a step these tests died on
    # the new one -- most recently `run_worker`, added by task-21106 to move
    # Actor Pack recovery off the construction path. `spec=` tracks the class:
    # a genuinely new dependency is satisfied, while a typo or an attribute
    # that does not exist on TldwCli still raises. Only the seams under test
    # are wired for real.
    fake_app = Mock(spec=TldwCli)
    fake_app.citation_artifact_ownership_coordinator = SimpleNamespace(
        writes_enabled=enabled
    )
    fake_app._reconcile_citation_artifact_ownership = reconcile
    fake_app._create_deferred_startup_task = capture

    TldwCli._schedule_deferred_startup_work(fake_app)

    # Assert on this task by NAME, not by position or by the total. Deferred
    # startup schedules unrelated work too (a subscription reconcile lands
    # first, unconditionally), so a count or an index pins the shape of the
    # whole method instead of the policy gate this test is about -- and breaks
    # every time an unrelated step is added.
    citation_tasks = [
        name
        for _, name in scheduled
        if name == "deferred_citation_artifact_reconciliation"
    ]
    assert len(citation_tasks) == expected_tasks


@pytest.mark.parametrize(("enabled", "expected_tasks"), [(False, 0), (True, 1)])
def test_legacy_citation_migration_is_deferred_and_policy_gated(
    enabled: bool,
    expected_tasks: int,
) -> None:
    """One bounded migration idle unit starts only after the write switch."""

    from tldw_chatbook.app import TldwCli

    scheduled: list[tuple[object, str]] = []

    def capture(coroutine, *, name: str):
        scheduled.append((coroutine, name))
        coroutine.close()

    async def migrate() -> None:
        return None

    # See the sibling test above for why this is a spec'd Mock and why the
    # assertion is by name rather than by count (TASK-21566).
    fake_app = Mock(spec=TldwCli)
    fake_app.citation_artifact_ownership_coordinator = None
    fake_app.citation_legacy_migration_service = SimpleNamespace(
        writes_enabled=enabled,
        ready=enabled,
    )
    fake_app._migrate_legacy_citations_idle_unit = migrate
    fake_app._create_deferred_startup_task = capture

    TldwCli._schedule_deferred_startup_work(fake_app)

    migration_tasks = [
        name for _, name in scheduled if name == "deferred_legacy_citation_migration"
    ]
    assert len(migration_tasks) == expected_tasks


@pytest.mark.asyncio
async def test_deferred_migration_drains_bounded_batches_and_multiple_conversations(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Deferred work yields between 100-message units until every conversation ends."""

    import tldw_chatbook.app as app_module
    from Tests.Chat.test_citation_legacy_migration import (
        CODEC,
        _record,
        _repository,
        _write_sidecar,
    )
    from tldw_chatbook.Chat.citation_legacy_migration import (
        CitationLegacyMigrationService,
        LegacyMigrationState,
    )
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(
        tmp_path / "deferred-migration.sqlite",
        client_id="deferred-migration-test",
    )
    try:
        first_conversation = db.add_conversation(
            {
                "id": "a-conversation",
                "title": "First migration",
                "character_id": None,
            }
        )
        first_ids = [f"first-message-{ordinal:04d}" for ordinal in range(205)]
        for message_id in first_ids:
            db.add_message(
                {
                    "id": message_id,
                    "conversation_id": first_conversation,
                    "sender": "assistant",
                    "content": "Legacy answer [1].",
                }
            )
        second_conversation = db.add_conversation(
            {
                "id": "b-conversation",
                "title": "Second migration",
                "character_id": None,
            }
        )
        second_ids = ["second-message-0000"]
        db.add_message(
            {
                "id": second_ids[0],
                "conversation_id": second_conversation,
                "sender": "assistant",
                "content": "Legacy answer [1].",
            }
        )
        sidecar = tmp_path / "chat_rag_context.json"
        _write_sidecar(sidecar, first_conversation, first_ids)
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        payload["conversations"][second_conversation] = {
            message_id: {
                **_record(message_id),
                "conversation_id": second_conversation,
            }
            for message_id in second_ids
        }
        sidecar.write_text(json.dumps(payload), encoding="utf-8")
        migration = CitationLegacyMigrationService(
            db=db,
            repository=_repository(db),
            sidecar_path=sidecar,
            fingerprint_codec=CODEC,
        )
        processed: list[int] = []
        original_migrate = migration.migrate_idle_unit

        def record_migration_unit():
            result = original_migrate()
            processed.append(result.processed_messages)
            return result

        migration.migrate_idle_unit = record_migration_unit
        real_sleep = asyncio.sleep
        yielded: list[float] = []

        async def record_yield(delay: float) -> None:
            yielded.append(delay)
            await real_sleep(0)

        monkeypatch.setattr(app_module.asyncio, "sleep", record_yield)
        fake_app = SimpleNamespace(
            citation_legacy_migration_service=migration,
            loguru_logger=Mock(),
        )

        await app_module.TldwCli._migrate_legacy_citations_idle_unit(fake_app)

        assert processed == [100, 100, 5, 1]
        assert yielded == [0, 0, 0]
        assert (
            migration.get_journal(first_conversation).state
            is LegacyMigrationState.COMPLETE
        )
        assert (
            migration.get_journal(second_conversation).state
            is LegacyMigrationState.COMPLETE
        )
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_deferred_migration_is_single_flight(monkeypatch) -> None:
    """Concurrent scheduler calls share one migration driver."""

    import tldw_chatbook.app as app_module
    from tldw_chatbook.Chat.citation_legacy_migration import (
        LegacyMigrationBatchResult,
        LegacyMigrationState,
    )

    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def blocked_to_thread(function):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return function()

    migration = SimpleNamespace(
        ready=True,
        writes_enabled=True,  # TASK-33620.8: the driver gates on the switch
        migrate_idle_unit=lambda: LegacyMigrationBatchResult(
            state=LegacyMigrationState.COMPLETE
        ),
    )
    fake_app = SimpleNamespace(
        citation_legacy_migration_service=migration,
        loguru_logger=Mock(),
    )
    monkeypatch.setattr(app_module.asyncio, "to_thread", blocked_to_thread)

    first = asyncio.create_task(
        app_module.TldwCli._migrate_legacy_citations_idle_unit(fake_app)
    )
    await started.wait()
    second = asyncio.create_task(
        app_module.TldwCli._migrate_legacy_citations_idle_unit(fake_app)
    )
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(first, second)

    assert calls == 1


@pytest.mark.asyncio
async def test_deferred_migration_retries_exceptions_with_bounded_backoff(
    monkeypatch,
) -> None:
    """A transient worker error gets one bounded retry path instead of a task storm."""

    import tldw_chatbook.app as app_module
    from tldw_chatbook.Chat.citation_legacy_migration import (
        LegacyMigrationBatchResult,
        LegacyMigrationState,
    )

    calls = 0
    delays: list[float] = []

    def migrate_idle_unit():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient")
        return LegacyMigrationBatchResult(state=LegacyMigrationState.COMPLETE)

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    fake_app = SimpleNamespace(
        citation_legacy_migration_service=SimpleNamespace(
            ready=True,
            writes_enabled=True,  # TASK-33620.8
            migrate_idle_unit=migrate_idle_unit,
        ),
        loguru_logger=Mock(),
    )
    monkeypatch.setattr(app_module.asyncio, "sleep", record_sleep)

    await app_module.TldwCli._migrate_legacy_citations_idle_unit(fake_app)

    assert calls == 2
    assert delays == [1]


@pytest.mark.asyncio
async def test_deferred_migration_backs_off_running_guard_failures(
    monkeypatch,
) -> None:
    """A retryable guard result yields bounded backoff instead of a hot loop."""

    import tldw_chatbook.app as app_module
    from tldw_chatbook.Chat.citation_legacy_migration import (
        LegacyMigrationBatchResult,
        LegacyMigrationState,
    )

    calls = 0
    delays: list[float] = []

    def migrate_idle_unit():
        nonlocal calls
        calls += 1
        return LegacyMigrationBatchResult(
            state=(
                LegacyMigrationState.RUNNING
                if calls < 3
                else LegacyMigrationState.COMPLETE
            ),
            reason_code=("legacy_cutover_guard_failed" if calls < 3 else None),
        )

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    fake_app = SimpleNamespace(
        citation_legacy_migration_service=SimpleNamespace(
            ready=True,
            writes_enabled=True,  # TASK-33620.8
            migrate_idle_unit=migrate_idle_unit,
        ),
        loguru_logger=Mock(),
    )
    monkeypatch.setattr(app_module.asyncio, "sleep", record_sleep)

    await app_module.TldwCli._migrate_legacy_citations_idle_unit(fake_app)

    assert calls == 3
    assert delays == [1, 2]


@pytest.mark.asyncio
async def test_deferred_migration_isolates_terminal_failures_and_drains_later_work(
    monkeypatch,
) -> None:
    """Malformed conversations do not consume the retry budget for later work."""

    import tldw_chatbook.app as app_module
    from tldw_chatbook.Chat.citation_legacy_migration import (
        LegacyMigrationBatchResult,
        LegacyMigrationState,
    )

    results = iter(
        (
            LegacyMigrationBatchResult(
                state=LegacyMigrationState.RUNNING,
                reason_code="legacy_cutover_guard_failed",
            ),
            LegacyMigrationBatchResult(
                state=LegacyMigrationState.RUNNING,
                reason_code="legacy_batch_invalid",
            ),
            LegacyMigrationBatchResult(
                state=LegacyMigrationState.RUNNING,
                reason_code="legacy_field_too_large",
            ),
            LegacyMigrationBatchResult(
                state=LegacyMigrationState.RUNNING,
                reason_code="legacy_source_unavailable",
            ),
            LegacyMigrationBatchResult(
                state=LegacyMigrationState.COMPLETE,
                processed_messages=1,
            ),
        )
    )
    calls = 0
    delays: list[float] = []

    def migrate_idle_unit():
        nonlocal calls
        calls += 1
        return next(results)

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    logger = Mock()
    fake_app = SimpleNamespace(
        citation_legacy_migration_service=SimpleNamespace(
            ready=True,
            writes_enabled=True,  # TASK-33620.8
            migrate_idle_unit=migrate_idle_unit,
        ),
        loguru_logger=logger,
    )
    monkeypatch.setattr(app_module.asyncio, "sleep", record_sleep)

    await app_module.TldwCli._migrate_legacy_citations_idle_unit(fake_app)

    assert calls == 5
    assert delays == [1, 0, 0, 0]
    assert [call.args[0] for call in logger.warning.call_args_list] == [
        f"Legacy citation migration retained retry state: reason_code={reason_code!r}"
        for reason_code in (
            "legacy_cutover_guard_failed",
            "legacy_batch_invalid",
            "legacy_field_too_large",
            "legacy_source_unavailable",
        )
    ]


@pytest.mark.asyncio
async def test_deferred_migration_rechecks_disabled_policy_between_units() -> None:
    """Turning off canonical writes stops the driver before another batch."""

    import tldw_chatbook.app as app_module
    from tldw_chatbook.Chat.citation_legacy_migration import (
        LegacyMigrationBatchResult,
        LegacyMigrationState,
    )

    class Migration:
        enabled = True
        calls = 0

        @property
        def writes_enabled(self) -> bool:
            # TASK-33620.8: the driver re-checks the canonical-write switch;
            # key readiness is acquired inside each unit (first use).
            return self.enabled

        def migrate_idle_unit(self):
            self.calls += 1
            self.enabled = False
            return LegacyMigrationBatchResult(state=LegacyMigrationState.RUNNING)

    migration = Migration()
    fake_app = SimpleNamespace(
        citation_legacy_migration_service=migration,
        loguru_logger=Mock(),
    )

    await app_module.TldwCli._migrate_legacy_citations_idle_unit(fake_app)

    assert migration.calls == 1


# bootstrap_profile (TASK-33260): these build real config/DB owners, whose
# reads go through the ADR-126 config admission. Under the per-test env
# redirect the admission fails closed with
# RecoveryRequired("raw_source_selection_changed") before the test body runs,
# which masked every assertion below; keeping the collection-time profile lets
# them report real results.
@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_ui_ready_before_nonessential_startup_services_finish(
    monkeypatch,
) -> None:
    """Optional audio/DB/cleanup startup work should not gate initial UI readiness."""

    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.Utils.db_status_manager import DBStatusManager
    from tldw_chatbook.Event_Handlers.TTS_Events.tts_events import TTSEventHandler
    from tldw_chatbook.Event_Handlers.STTS_Events.stts_events import STTSEventHandler
    from tldw_chatbook.app import TldwCli

    tts_started = asyncio.Event()
    stts_started = asyncio.Event()
    db_size_started = asyncio.Event()
    media_cleanup_started = asyncio.Event()
    release_optional_work = asyncio.Event()

    async def blocked_tts_init(self) -> None:
        tts_started.set()
        await release_optional_work.wait()

    async def blocked_stts_init(self) -> None:
        stts_started.set()
        await release_optional_work.wait()

    async def blocked_db_size_update(self) -> None:
        db_size_started.set()
        await release_optional_work.wait()

    async def blocked_media_cleanup(self) -> None:
        media_cleanup_started.set()
        await release_optional_work.wait()

    def test_cli_setting(section: str, key: str | None = None, default=None):
        if section == "splash_screen" and key == "enabled":
            return False
        if section == "media_cleanup" and key == "enabled":
            return True
        if section == "media_cleanup" and key == "cleanup_on_startup":
            return True
        return default

    monkeypatch.setattr(TTSEventHandler, "initialize_tts", blocked_tts_init)
    monkeypatch.setattr(STTSEventHandler, "initialize_stts", blocked_stts_init)
    monkeypatch.setattr(DBStatusManager, "update_db_sizes", blocked_db_size_update)
    monkeypatch.setattr(TldwCli, "perform_media_cleanup", blocked_media_cleanup)
    set_app_global(monkeypatch, "get_cli_setting", test_cli_setting)

    app = _build_test_app()

    async with app.run_test(size=(120, 36)):
        try:
            # Pilot.pause waits for every widget, including widgets being
            # replaced during startup. Only the readiness signals matter here.
            await _wait_until(lambda: app._ui_ready)
            await _wait_until(
                lambda: (
                    tts_started.is_set()
                    and stts_started.is_set()
                    and db_size_started.is_set()
                )
            )
            assert app._ui_ready is True

            await asyncio.sleep(0.2)
            assert media_cleanup_started.is_set() is False
        finally:
            release_optional_work.set()
            await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_startup_db_size_update_leaves_the_app_message_pump_free(
    monkeypatch,
) -> None:
    """TASK-47318: App messages keep moving while the DB sizes are read.

    Textual runs an App timer's callback on the App's message pump. Pointed
    straight at the async update, the startup timer made that pump await
    the stat thread, and every App message waited with it, typed keys
    included: on an ordinary start the thread spent 0.3-2.0 s waiting for
    the interpreter, and so did the first keys. Here the stat thread is held,
    the real ``DBStatusManager.update_db_sizes`` runs around it, and an App
    callback posted meanwhile must still run; the update's maintenance
    accounting must show it in flight, then settled once the thread is
    released.
    """

    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.Utils.db_status_manager import DBStatusManager

    collect_started = threading.Event()
    release_collect = threading.Event()
    original_collect = DBStatusManager._collect_db_sizes

    def held_collect(self):
        collect_started.set()
        assert release_collect.wait(timeout=30)
        return original_collect(self)

    monkeypatch.setattr(DBStatusManager, "_collect_db_sizes", held_collect)
    app = _build_test_app()
    manager = app.db_status_manager
    ran: list[str] = []

    # ``_wait_until`` sleeps on the loop, never through the pilot:
    # ``Pilot.pause`` first waits for the screen to process a message, which
    # a held App pump would never let it do.
    async with app.run_test(size=(120, 36)):
        try:
            await _wait_until(lambda: app._ui_ready, timeout_seconds=60.0)
            await _wait_until(collect_started.is_set, timeout_seconds=10.0)
            assert manager._maintenance_calls == 1

            app.call_later(lambda: ran.append("app callback"))
            # Other start-up work can still hold the App pump for a while on
            # a loaded machine; the stat thread is held for 30 s.
            await _wait_until(lambda: ran, timeout_seconds=10.0)
            # The callback ran while the update was still waiting on its thread.
            assert manager._maintenance_calls == 1
        finally:
            release_collect.set()

        await _wait_until(
            lambda: (
                manager._maintenance_calls == 0
                and not manager._maintenance_workers
                and getattr(app, "db_sizes_status", None) is not None
            ),
            # A real collection, which took seconds under machine load.
            timeout_seconds=30.0,
        )
        assert set(app.db_sizes_status) == {"prompts", "chachanotes", "media"}


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_periodic_db_size_tick_leaves_the_app_message_pump_free(
    monkeypatch,
) -> None:
    """TASK-47377: App messages keep moving while a periodic tick reads the DB sizes.

    The 120 s interval ran ``lambda: app.call_later(update_db_sizes)``, and
    Textual awaits a ``call_later`` callback on the App's message pump, so
    each tick held every App message, typed keys included, until its stat
    thread finished. It sits beside the start-up test and uses the same app
    factory and waits. The start-up update runs unheld and settles; then
    the interval is re-armed at 50 ms, the stat thread is held, and an App
    callback posted meanwhile must still run. The ticks that come while the
    update waits must not start more updates: one timer-started update runs
    at a time.
    """

    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.Utils.db_status_manager import DBStatusManager

    hold = threading.Event()
    collect_started = threading.Event()
    release_collect = threading.Event()
    original_collect = DBStatusManager._collect_db_sizes

    def held_collect(self):
        if hold.is_set():
            collect_started.set()
            assert release_collect.wait(timeout=30)
        return original_collect(self)

    monkeypatch.setattr(DBStatusManager, "_collect_db_sizes", held_collect)
    app = _build_test_app()
    manager = app.db_status_manager
    ran: list[str] = []

    def settled() -> bool:
        return (
            manager._maintenance_calls == 0
            and not manager._maintenance_workers
            and getattr(app, "db_sizes_status", None) is not None
        )

    # ``_wait_until`` sleeps on the loop, never through the pilot:
    # ``Pilot.pause`` first waits for the screen to process a message, which
    # a held App pump would never let it do.
    async with app.run_test(size=(120, 36)):
        try:
            await _wait_until(lambda: app._ui_ready, timeout_seconds=60.0)
            await _wait_until(settled, timeout_seconds=30.0)
            # Count the interval's ticks from here on, so the start-up
            # one-shot is not one of them. ``start_periodic_updates`` looks
            # the method up on the instance when it arms the interval.
            ticks: list[float] = []
            real_start = manager.start_update_task

            def counted_start() -> None:
                ticks.append(time.monotonic())
                real_start()

            monkeypatch.setattr(manager, "start_update_task", counted_start)
            hold.set()
            manager.start_periodic_updates(0.05)
            await _wait_until(collect_started.is_set, timeout_seconds=10.0)
            app.call_later(lambda: ran.append("app callback"))
            # Other App work can hold the pump for a while on a loaded
            # machine; the stat thread is held for 30 s.
            await _wait_until(lambda: ran, timeout_seconds=10.0)
            # Three more ticks come while the update still waits.
            seen = len(ticks)
            await _wait_until(lambda: len(ticks) >= seen + 3, timeout_seconds=10.0)
            assert manager._maintenance_calls == 1
        finally:
            release_collect.set()
            manager.stop_periodic_updates()

        # A real collection, which took seconds under machine load.
        await _wait_until(settled, timeout_seconds=30.0)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_shutdown_cancels_a_periodic_db_size_update_still_waiting(
    monkeypatch,
) -> None:
    """TASK-47377: a periodic tick's update is one of the app's deferred tasks.

    The app quits while a tick's stat thread is held. Shutdown cancels the
    update with the other deferred startup tasks; its maintenance count
    settles at once, and the shielded stat worker stays tracked until its
    thread returns.
    """

    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.Utils.db_status_manager import DBStatusManager

    hold = threading.Event()
    collect_started = threading.Event()
    release_collect = threading.Event()
    original_collect = DBStatusManager._collect_db_sizes

    def held_collect(self):
        if hold.is_set():
            collect_started.set()
            release_collect.wait(timeout=120)
        return original_collect(self)

    monkeypatch.setattr(DBStatusManager, "_collect_db_sizes", held_collect)
    app = _build_test_app()
    manager = app.db_status_manager
    safety: threading.Timer | None = None
    try:
        async with app.run_test(size=(120, 36)):
            try:
                await _wait_until(lambda: app._ui_ready, timeout_seconds=60.0)
                await _wait_until(
                    lambda: (
                        manager._maintenance_calls == 0
                        and not manager._maintenance_workers
                        and getattr(app, "db_sizes_status", None) is not None
                    ),
                    timeout_seconds=30.0,
                )
                hold.set()
                manager.start_periodic_updates(0.05)
                await _wait_until(collect_started.is_set, timeout_seconds=10.0)
                # Find the update the way shutdown sees it: one pending task
                # in the app's deferred-task registry.
                pending = [
                    t
                    for t in app._deferred_startup_tasks
                    if t.get_name() == "deferred_db_size_update" and not t.done()
                ]
                assert len(pending) == 1, (
                    "the tick's update is not one task the app tracks, so "
                    "shutdown cannot cancel it"
                )
                (task,) = pending
                # From the quit on, the thread is let go after 60 s whatever
                # happens, so a shutdown that waits for it fails the test
                # instead of hanging the run.
                safety = threading.Timer(60.0, release_collect.set)
                safety.start()
                quit_started = time.monotonic()
            except BaseException:
                # Let the held thread go first, so a failure here does not
                # also wait out its 120 s hold during shutdown.
                release_collect.set()
                raise
        shutdown_seconds = time.monotonic() - quit_started
        assert not release_collect.is_set(), (
            f"shutdown took {shutdown_seconds:.1f} s and outlasted the 60 s "
            "safety release: it waited for the held thread, or the machine "
            "was too loaded to tell"
        )
        assert task.cancelled()
        assert manager._maintenance_calls == 0
        assert manager._maintenance_workers
    finally:
        release_collect.set()
        if safety is not None:
            safety.cancel()
    await _wait_until(lambda: not manager._maintenance_workers, timeout_seconds=30.0)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_tts_handler_initializes_on_first_use(monkeypatch) -> None:
    """TTS event paths can initialize the handler lazily after startup."""

    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.Event_Handlers.TTS_Events.tts_events import TTSEventHandler

    initialized = asyncio.Event()

    async def initialize_tts(self) -> None:
        initialized.set()

    monkeypatch.setattr(TTSEventHandler, "initialize_tts", initialize_tts)

    app = _build_test_app()

    assert app._tts_handler is None
    handler = await app._ensure_tts_handler()

    assert initialized.is_set()
    assert handler is app._tts_handler
    assert handler._profile_service_loader == app._ensure_tts_profile_service
    assert app._tts_profile_service is None


@pytest.mark.asyncio
async def test_tts_profile_open_keeps_helper_startup_off_the_ui_loop(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """A slow fixed-helper open must not prevent the UI loop from advancing."""

    from tldw_chatbook.TTS.profile_repository import TTSProfileRepository

    worker_started = threading.Event()
    release_worker = threading.Event()
    worker_threads: list[int] = []

    def blocked_worker_open(self) -> None:
        worker_threads.append(threading.get_ident())
        worker_started.set()
        assert release_worker.wait(timeout=3)

    monkeypatch.setattr(TTSProfileRepository, "_worker_open", blocked_worker_open)
    repository = TTSProfileRepository(tmp_path / "profiles.sqlite3")
    open_task = asyncio.create_task(repository.open())
    primary_error: BaseException | None = None
    try:
        assert await asyncio.to_thread(worker_started.wait, 3)
        await asyncio.sleep(0)
        assert open_task.done() is False
        assert len(worker_threads) == 1
        assert worker_threads[0] != threading.get_ident()
    except BaseException as error:  # noqa: BLE001 - settle test ownership before redelivering the primary signal
        primary_error = error
    finally:
        release_worker.set()
        try:
            try:
                await open_task
            except BaseException as error:  # noqa: BLE001 - opening failure must not skip repository cleanup
                if primary_error is None:
                    primary_error = error
        finally:
            try:
                await repository.close()
            except BaseException:
                if primary_error is None:
                    raise
    if primary_error is not None:
        raise primary_error


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_phase", ["assertion", "open", "assertion_and_open"])
async def test_tts_ui_loop_guard_settles_owner_when_its_checks_fail(
    monkeypatch, tmp_path, failure_phase
):
    """Exercise the guard's own failure path with its real executor owner."""
    from tldw_chatbook.TTS.profile_repository import TTSProfileRepository

    assertion_error = AssertionError("injected scheduling assertion")
    open_error = RuntimeError("injected open failure")
    close_error = RuntimeError("injected close diagnostic")
    test_task = asyncio.current_task()
    real_sleep = asyncio.sleep
    real_open, real_close = TTSProfileRepository.open, TTSProfileRepository.close
    owners, open_tasks, closed = [], [], []

    async def observed_open(repository):
        owners.append(repository)
        open_tasks.append(asyncio.current_task())
        await real_open(repository)
        if failure_phase in {"open", "assertion_and_open"}:
            raise open_error

    async def observed_close(repository):
        try:
            await real_close(repository)
        finally:
            closed.append(repository)
        raise close_error

    async def fail_assertion(delay):
        if asyncio.current_task() is test_task and failure_phase != "open":
            raise assertion_error
        await real_sleep(delay)

    monkeypatch.setattr(TTSProfileRepository, "open", observed_open)
    monkeypatch.setattr(TTSProfileRepository, "close", observed_close)
    monkeypatch.setattr(asyncio, "sleep", fail_assertion)
    try:
        with pytest.raises(BaseException) as caught:
            await test_tts_profile_open_keeps_helper_startup_off_the_ui_loop(
                monkeypatch, tmp_path
            )
        expected = open_error if failure_phase == "open" else assertion_error
        assert caught.value is expected
        assert len(owners) == 1 and closed == owners
        assert all(task.done() for task in open_tasks)
        assert owners[0]._executor is None and owners[0]._executor_shutdown
    finally:
        # Even the expected RED against the old guard settles its test owner.
        for task in open_tasks:
            try:
                await task
            except BaseException:  # noqa: BLE001, S110 - consume injected test failure before owner teardown
                pass
        for owner in owners:
            await real_close(owner)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_stts_handler_initializes_on_first_use(monkeypatch) -> None:
    """S/TT/S command paths can initialize the handler lazily after startup."""

    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.Event_Handlers.STTS_Events.stts_events import STTSEventHandler

    initialized = asyncio.Event()

    async def initialize_stts(self) -> None:
        initialized.set()

    monkeypatch.setattr(STTSEventHandler, "initialize_stts", initialize_stts)

    app = _build_test_app()

    assert app._stts_handler is None
    handler = await app._ensure_stts_handler()

    assert initialized.is_set()
    assert handler is app._stts_handler
