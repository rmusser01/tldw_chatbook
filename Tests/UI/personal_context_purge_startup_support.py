"""Finite creator-owned resources for unmounted purge startup tests."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from types import SimpleNamespace

from Tests.fixtures.agent_dispatch_resources import _native_is_live
from Tests.RuntimePolicy.test_runtime_policy_full_app import ControllableRuntimeStore
from Tests.UI.app_factory import build_test_app_config
from tldw_chatbook import app as app_module
from tldw_chatbook import app_feature_glue, app_service_wiring
from tldw_chatbook import config
from tldw_chatbook.DB.Evals_DB import EvalsDB
from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Notifications import ClientNotificationsDB
from tldw_chatbook.runtime_policy.bootstrap import load_runtime_policy_for_app
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.Utils.instance_lock import InstanceLockStatus


@contextmanager
def startup_database_owners(monkeypatch, root):
    """Retain original native identities; never close foreign or worker handles."""
    current = threading.current_thread()
    owners, readers = [], []
    with monkeypatch.context() as patch:
        for cls in (
            LibraryCollectionsDB,
            WorkspaceDB,
            SubscriptionsDB,
            EvalsDB,
            ClientNotificationsDB,
            ScheduledTasksDB,
        ):
            saved_init = cls.__init__
            saved_open = (
                cls._open_connection
                if cls is ClientNotificationsDB
                else cls._get_connection
            )
            method = (
                "_open_connection"
                if cls is ClientNotificationsDB
                else "_get_connection"
            )

            def initialize(owner, *args, original=saved_init, **options):
                record = SimpleNamespace(
                    owner=owner, creator=threading.current_thread(), natives={}
                )
                owners.append(record)
                original(owner, *args, **options)
                if str(owner.db_path) != ":memory:":
                    assert owner.db_path.parent == root

            def opened(owner, *args, original=saved_open, **options):
                connection = original(owner, *args, **options)
                record = next(value for value in owners if value.owner is owner)
                record.natives[id(connection)] = (
                    connection,
                    threading.current_thread(),
                )
                return connection

            patch.setattr(cls, "__init__", initialize)
            patch.setattr(cls, method, opened)

        saved_discovery = SyncStateRepository._purge_discovery_transaction

        @contextmanager
        def discovery(state, **options):
            with saved_discovery(state, **options) as connection:
                assert connection.in_transaction
                readers.append((connection, threading.current_thread()))
                yield connection
            assert threading.current_thread() is readers[-1][1]
            assert not _native_is_live(connection)

        patch.setattr(SyncStateRepository, "_purge_discovery_transaction", discovery)
        try:
            yield owners, readers
        finally:
            failures = []
            for record in reversed(owners):
                try:
                    assert record.creator is current
                    participant = getattr(
                        record.owner, "_maintenance_participant", None
                    )
                    known = {
                        connection for connection, _creator in record.natives.values()
                    }
                    assert participant is None or set(participant.connections) <= known
                    live = [
                        (connection, creator)
                        for connection, creator in record.natives.values()
                        if _native_is_live(connection)
                    ]
                    assert all(creator is current for _connection, creator in live)
                    if type(record.owner) is ScheduledTasksDB:
                        assert not live
                    elif live:
                        record.owner.close()
                    assert all(not _native_is_live(connection) for connection in known)
                except Exception as error:  # noqa: BLE001 - aggregate exact owned retirement failures
                    failures.append(error)
            try:
                assert readers and all(
                    creator is current and not _native_is_live(connection)
                    for connection, creator in readers
                )
            except AssertionError as error:
                failures.append(error)
            if failures:
                raise ExceptionGroup("Purge startup native retirement failed", failures)


def configure_unmounted_startup(monkeypatch, root):
    """Stub unrelated phase-three work while keeping real runtime/Sync wiring."""
    config_value = build_test_app_config()
    monkeypatch.setattr(app_module, "load_settings", lambda: config_value)
    monkeypatch.setattr(
        app_module, "get_cli_setting", lambda _section, _key=None, default=None: default
    )
    monkeypatch.setattr(app_module, "_select_profile_database", lambda *_args, **_options: None)
    monkeypatch.setattr(
        app_module, "save_setting_to_cli_config", lambda *_args, **_options: True
    )
    monkeypatch.setattr(
        app_module,
        "acquire_profile_instance_lock",
        lambda _path: InstanceLockStatus(acquired=True),
    )
    for method, attribute, value in (
        ("_init_notes_service", "notes_service", None),
        ("_init_prompts_service", "prompts_service_initialized", False),
        ("_init_providers_models", "providers_models", {}),
    ):
        monkeypatch.setattr(
            app_module.TldwCli,
            method,
            lambda app, *_args, name=attribute, result=value: setattr(
                app, name, result
            ),
        )
    monkeypatch.setattr(
        app_module.TldwCli,
        "_init_media_db",
        lambda app: (
            setattr(app, "media_db", None),
            setattr(app, "_media_types_for_ui", ["All Media"]),
        ),
    )
    monkeypatch.setattr(app_module, "get_user_data_dir", lambda: root)
    monkeypatch.setattr(app_feature_glue, "get_user_data_dir", lambda: root)
    monkeypatch.setattr(app_service_wiring, "get_user_data_dir", lambda: root)
    for function, name in (
        ("get_library_collections_db_path", "collections.sqlite"),
        ("get_workspaces_db_path", "workspaces.sqlite"),
        ("get_subscriptions_db_path", "subscriptions.sqlite"),
        ("get_scheduled_tasks_db_path", "scheduled_tasks.sqlite"),
        ("get_research_db_path", "research.sqlite"),
        ("get_writing_db_path", "writing.sqlite"),
    ):
        monkeypatch.setattr(app_service_wiring, function, lambda filename=name: root / filename)
    monkeypatch.setattr(
        app_feature_glue, "get_subscriptions_db_path", lambda: root / "subscriptions.sqlite"
    )
    monkeypatch.setattr(app_service_wiring, "get_notifications_db_path", lambda: ":memory:")
    monkeypatch.setattr(config, "get_evals_db_path", lambda: root / "evals.sqlite")
    store = ControllableRuntimeStore()
    monkeypatch.setattr(
        app_module,
        "load_runtime_policy_for_app",
        lambda app: load_runtime_policy_for_app(app, store=store),
    )
