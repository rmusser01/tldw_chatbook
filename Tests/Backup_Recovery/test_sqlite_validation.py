"""Real staged SQLite validation under installed recovery policies."""

import importlib
import shutil
import sqlite3
import struct
import time
from contextlib import closing, contextmanager
from dataclasses import replace
from threading import Event

import pytest

from Tests.Backup_Recovery.test_core_owners import core_store, seed_domain  # noqa: F401
from Tests.Backup_Recovery.test_domain_owners import adapter as domain_adapter
from Tests.Backup_Recovery.test_domain_owners import (  # noqa: F401
    domain_store,
    study_store,
)
from Tests.Backup_Recovery.test_operational_owners import STORES, operational_adapter
from Tests.Backup_Recovery.test_participant_lifetimes import (
    local_root as local_root,  # noqa: PLC0414
    # Register the cleanup fixture used by domain_store and study_store.
    opened as opened,  # noqa: PLC0414
)
from tldw_chatbook.Backup_Recovery import sqlite_validation as validation
from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
from tldw_chatbook.DB.private_sqlite import open_recovery_validation
from tldw_chatbook.DB.recovery_core import core_adapters
from tldw_chatbook.DB.recovery_sqlite import _validate_sqlite
from tldw_chatbook.Research_Interop.recovery import recovery_adapters


def research_candidate(tmp_path):
    owner = recovery_adapters()[0]
    path = tmp_path / "research.db"
    with closing(sqlite3.connect(path)) as db:
        for sql in owner.schema_policy().schema_sql[0][1]:
            if not sql.startswith("CREATE TABLE sqlite_sequence"):
                db.execute(sql)
        db.execute(
            "INSERT INTO research_runs(id,query,created_at,updated_at) VALUES ('kept','nebula','now','now')"
        )
        db.commit()
    return owner, path


def test_unknown_trigger_is_rejected_before_migration(tmp_path):
    candidate = tmp_path / "hostile.db"
    with sqlite3.connect(candidate) as db:
        db.executescript(
            "CREATE TABLE payload(x); CREATE TRIGGER surprise AFTER INSERT ON payload "
            "BEGIN DELETE FROM payload; END;"
        )
    assert "unsupported_schema" in validate_candidate(
        core_adapters()[0], candidate, Event(), migrate=True
    )


def test_real_installed_core_and_fts_survive(core_store):  # noqa: F811
    name, path, store, _ = core_store
    seed_domain(name, store)
    store.close()
    owner = next(
        a
        for a in core_adapters()
        if a.owner_id
        == "db."
        + name
        + (".primary" if name in {"chachanotes", "media", "prompts"} else "")
    )
    assert validate_candidate(owner, path, Event(), migrate=False) == ()
    fts = {
        "chachanotes": "messages_fts",
        "media": "media_fts",
        "prompts": "prompts_fts",
    }.get(name)
    if fts:
        with open_recovery_validation(owner.owner_id, path, writable=False) as db:
            assert db.execute(
                f"SELECT count(*) FROM {fts} WHERE {fts} MATCH 'nebula'"
            ).fetchone() == (1,)


@pytest.mark.parametrize("core_store", ["chachanotes"], indirect=True)
def test_installed_reference_does_not_materialize_catalog_per_statement(
    core_store,  # noqa: F811
    monkeypatch,
):
    _, path, store, _ = core_store
    store.close()
    owner = validation._installed_owner("db.chachanotes.primary")
    catalog = validation._catalog
    calls = []

    def observed(connection):
        result = catalog(connection)
        calls.append(result)
        return result

    monkeypatch.setattr(validation, "_catalog", observed)
    assert validate_candidate(owner, path, Event(), migrate=False) == ()
    assert len(calls) == 2 and calls[0] == calls[1]


@pytest.mark.parametrize("limit,value", [("_CATALOG_LIMIT", 0), ("_CATALOG_BYTES", 1)])
def test_reference_catalog_limits_refuse_before_next_installed_statement(
    monkeypatch, limit, value
):
    from tldw_chatbook.DB import private_sqlite

    connect = private_sqlite.connect_private_sqlite
    tables = []

    def observed(*args, **kwargs):
        connection = connect(*args, **kwargs)

        def authorize(action, first, second, database, source):
            if action == sqlite3.SQLITE_CREATE_TABLE:
                tables.append(first)
            return sqlite3.SQLITE_OK

        connection.set_authorizer(authorize)
        return connection

    monkeypatch.setattr(private_sqlite, "connect_private_sqlite", observed)
    monkeypatch.setattr(validation, limit, value)
    with pytest.raises(ValueError, match="^sqlite_resource_limit$"):
        validation._reference(("CREATE TABLE naïve(x)", "CREATE TABLE extra(y)"))
    assert tables == ["naïve"]


@pytest.fixture
def legacy_fts_metadata(monkeypatch):
    """Replay SQLite 3.37's declaration callbacks on a real frozen candidate."""
    from tldw_chatbook.DB import private_sqlite

    original = private_sqlite.open_recovery_validation

    def install(
        *,
        query='PRAGMA table_xinfo("character_cards_fts")',
        extra=None,
        failure=None,
    ):
        observed = []

        @contextmanager
        def open_candidate(*args, **kwargs):
            with original(*args, **kwargs) as (connection, restrictions):
                observed.append(restrictions)

                class Candidate:
                    def __getattr__(self, name):
                        return getattr(connection, name)

                    def execute(self, sql):
                        if sql == query:
                            callbacks = [
                                (
                                    sqlite3.SQLITE_UPDATE,
                                    "sqlite_master",
                                    column,
                                    "main",
                                    None,
                                )
                                for column in (
                                    "type",
                                    "name",
                                    "tbl_name",
                                    "rootpage",
                                    "sql",
                                )
                            ]
                            if extra is not None:
                                callbacks.append(extra)
                            for callback in callbacks:
                                if (
                                    restrictions.authorize(*callback)
                                    != sqlite3.SQLITE_OK
                                ):
                                    raise sqlite3.OperationalError(
                                        "declaration refused"
                                    )
                            if failure == "prepare":
                                raise sqlite3.OperationalError(
                                    "metadata preparation failed"
                                )
                            if failure == "iterate":

                                class FailedCursor:
                                    def __iter__(self):
                                        raise sqlite3.OperationalError(
                                            "metadata iteration failed"
                                        )

                                return FailedCursor()
                        return connection.execute(sql)

                yield Candidate(), restrictions

        monkeypatch.setattr(private_sqlite, "open_recovery_validation", open_candidate)
        return observed

    return install


@pytest.mark.parametrize("core_store", ["chachanotes"], indirect=True)
@pytest.mark.parametrize("migrate", [False, True])
def test_legacy_fts_metadata_accepts_frozen_candidate_without_changes(
    core_store,  # noqa: F811
    legacy_fts_metadata,
    migrate,
):
    _, path, store, _ = core_store
    store.close()
    before = path.read_bytes()
    observed = legacy_fts_metadata()
    owner = validation._installed_owner("chat.attachments")
    assert validate_candidate(owner, path, Event(), migrate=migrate) == ()
    assert path.read_bytes() == before
    for column in ("type", "name", "tbl_name", "rootpage", "sql"):
        assert (
            observed[0].authorize(
                sqlite3.SQLITE_UPDATE, "sqlite_master", column, "main", None
            )
            == sqlite3.SQLITE_DENY
        )


@pytest.mark.parametrize("core_store", ["chachanotes"], indirect=True)
@pytest.mark.parametrize("failure", ["prepare", "iterate"])
def test_legacy_fts_metadata_refusal_closes_declaration_scope(
    core_store,  # noqa: F811
    legacy_fts_metadata,
    failure,
):
    _, path, store, _ = core_store
    store.close()
    before = path.read_bytes()
    observed = legacy_fts_metadata(failure=failure)
    owner = validation._installed_owner("chat.attachments")
    assert validate_candidate(owner, path, Event(), migrate=False) == (
        "sqlite_validation_unavailable",
    )
    assert (
        observed[0].authorize(
            sqlite3.SQLITE_UPDATE, "sqlite_master", "type", "main", None
        )
        == sqlite3.SQLITE_DENY
    )
    assert path.read_bytes() == before


@pytest.mark.parametrize("core_store", ["chachanotes"], indirect=True)
@pytest.mark.parametrize(
    "extra",
    [
        (sqlite3.SQLITE_UPDATE, "sqlite_master", "rowid", "main", None),
        (sqlite3.SQLITE_UPDATE, "notes", "content", "main", None),
        (sqlite3.SQLITE_UPDATE, "sqlite_master", "type", "temp", None),
        (sqlite3.SQLITE_UPDATE, "sqlite_master", "type", "main", "surprise"),
        (sqlite3.SQLITE_INSERT, "sqlite_master", None, "main", None),
        (sqlite3.SQLITE_DELETE, "sqlite_master", None, "main", None),
    ],
)
def test_legacy_fts_metadata_refuses_unrelated_writes(
    core_store,  # noqa: F811
    legacy_fts_metadata,
    extra,
):
    _, path, store, _ = core_store
    store.close()
    before = path.read_bytes()
    legacy_fts_metadata(extra=extra)
    owner = validation._installed_owner("chat.attachments")
    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "sqlite_validation_unavailable",
    )
    assert path.read_bytes() == before


@pytest.mark.parametrize("core_store", ["chachanotes"], indirect=True)
@pytest.mark.parametrize(
    "query",
    [
        'PRAGMA table_xinfo("canvas_revisions")',
        'PRAGMA index_list("character_cards_fts")',
    ],
)
def test_legacy_fts_declaration_permission_is_only_for_fts_columns(
    core_store,  # noqa: F811
    legacy_fts_metadata,
    query,
):
    _, path, store, _ = core_store
    store.close()
    legacy_fts_metadata(query=query)
    owner = validation._installed_owner("chat.attachments")
    assert validate_candidate(owner, path, Event(), migrate=False) == (
        "sqlite_validation_unavailable",
    )


@pytest.mark.parametrize("core_store", ["chachanotes"], indirect=True)
def test_legacy_fts_metadata_does_not_inspect_uninstalled_catalog(
    core_store,  # noqa: F811
    legacy_fts_metadata,
):
    _, path, store, _ = core_store
    store.close()
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE VIRTUAL TABLE surprise USING fts5(content)")
    before = path.read_bytes()
    legacy_fts_metadata(failure="prepare")
    owner = validation._installed_owner("chat.attachments")
    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "unsupported_schema",
    )
    assert path.read_bytes() == before


def test_owned_tts_reference_digest_checked_on_restricted_connection(tmp_path):
    import hashlib

    from tldw_chatbook.TTS.profile_schema import open_profile_store
    from tldw_chatbook.TTS.recovery import recovery_adapters

    path = tmp_path / "tts.db"
    with closing(open_profile_store(path)) as db:
        # Existing constructor supplies the real installed v4 layout.
        db.execute(
            "INSERT INTO tts_generation_profiles VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "p",
                "Voice",
                "voice",
                "openai",
                "tts-1",
                "alloy",
                "wav",
                1.0,
                "{}",
                1,
                "2026-01-01",
                "2026-01-01",
            ),
        )
        db.execute(
            "INSERT INTO tts_profile_clone_references VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "p",
                "r",
                b"voice",
                "Transcript",
                hashlib.sha256(b"voice").hexdigest(),
                5,
                1,
                8000,
                1,
                "pcm_s16le",
                "2026-01-01",
                "2026-01-01",
                None,
                None,
            ),
        )
        db.commit()
    owner = next(a for a in recovery_adapters() if a.owner_id == "tts.profile_store")
    assert validate_candidate(owner, path, Event(), migrate=False) == ()
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE tts_profile_clone_references SET wav_bytes=?", (b"wrong",))
        db.commit()
    assert validate_candidate(owner, path, Event(), migrate=False) == (
        "tts_reference_digest_mismatch",
    )


def test_actual_domain_owners(domain_store):  # noqa: F811
    name, path, service = domain_store
    service.close()
    assert validate_candidate(domain_adapter(name), path, Event(), migrate=False) == ()


@pytest.mark.parametrize("name", tuple(STORES))
def test_actual_operational_owners(tmp_path, name):
    path = tmp_path / "operational.db"
    module, symbol, *_ = STORES[name]
    constructor = getattr(importlib.import_module("tldw_chatbook." + module), symbol)
    if name == "agent_runs":
        from Tests.agent_runs_owner import owned_agent_runs_db

        constructor = owned_agent_runs_db
    # File Notes' unrelated filesystem admission needs the app config selector.
    # Its actual memory constructor gives the identical schema to stage here.
    store = (
        constructor(":memory:")
        if name == "file_notes"
        else constructor(db_path=path)
        if name == "kanban"
        else constructor(path)
    )
    try:
        if name == "file_notes":
            with closing(sqlite3.connect(path)) as destination:
                store._get_connection().backup(destination)
        if name in {"kanban", "notifications", "events", "sync"}:
            store._ensure_schema()
    finally:
        if hasattr(store, "close"):
            store.close()
    assert (
        validate_candidate(operational_adapter(name), path, Event(), migrate=False)
        == ()
    )


def test_shared_study_assets_and_memberships(study_store):  # noqa: F811
    path, _ = study_store
    for identity in (
        "study.local",
        "quiz.local",
        "notes.sync_bindings",
        "chat.attachments",
    ):
        assert (
            validate_candidate(
                validation._installed_owner(identity), path, Event(), migrate=False
            )
            == ()
        )
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE flashcard_assets SET content=x'00'")
        db.commit()
    assert validate_candidate(
        validation._installed_owner("study.local"), path, Event(), migrate=False
    ) == ("missing_required_asset",)


def test_recovered_catalog_domain_validation_uses_candidate_only(tmp_path, local_root):
    from tldw_chatbook.Backup_Recovery.recovered_media import RecoveredMedia

    source = tmp_path / "source"
    source.write_bytes(b"opaque media")
    store = RecoveredMedia(tmp_path / "recovered")
    asset = store.retain(
        source, profile="p", message="m", slug="s", media_type="image/png"
    )
    owner = store.recovery_adapter()
    assert validate_candidate(owner, store.db_path, Event(), migrate=False) == ()
    # Cross-owner file validation needs the caller's staging map: this entry
    # checks the catalog, and cannot follow a locator to source bytes.
    store.resolve(asset)[1].unlink()
    assert validate_candidate(owner, store.db_path, Event(), migrate=False) == ()
    with closing(sqlite3.connect(store.db_path)) as db:
        db.execute("INSERT INTO operations VALUES (?,'retain')", (asset,))
        db.commit()
    assert validate_candidate(owner, store.db_path, Event(), migrate=False) == (
        "recovered_operation_pending",
    )


def test_inert_trusted_schema_pragma_is_not_accepted(tmp_path, monkeypatch):
    from tldw_chatbook.DB import private_sqlite

    owner, path = research_candidate(tmp_path)
    connector = private_sqlite._connect_registered_sqlite

    class UnsupportedTrust:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def execute(self, query, *args):
            if query == "PRAGMA trusted_schema":
                return self.connection.execute("SELECT 1")
            return self.connection.execute(query, *args)

    monkeypatch.setattr(
        private_sqlite,
        "_connect_registered_sqlite",
        lambda *a, **kw: UnsupportedTrust(connector(*a, **kw)),
    )
    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "sqlite_security_unavailable",
    )


def test_research_older_migration_preserves_committed_rows(tmp_path):
    owner, path = research_candidate(tmp_path)
    assert validate_candidate(owner, path, Event(), migrate=False) == ()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (0,)
    assert validate_candidate(owner, path, Event(), migrate=True) == ()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (1,)
        assert db.execute(
            "SELECT query,lease_attempts FROM research_runs"
        ).fetchall() == [("nebula", 0)]


@pytest.mark.parametrize("core_store", ["prompts-v5"], indirect=True)
def test_prompt_v4_staged_migration_preserves_source_and_prompt_data(
    core_store,  # noqa: F811
    tmp_path,
):
    from shutil import copyfile

    name, source, store, db = core_store
    seed_domain(name, store)
    db.execute("DROP TABLE LocalPromptDrafts")
    db.execute("UPDATE schema_version SET version=4")
    db.commit()
    store.close()
    before = source.read_bytes()
    owner = next(a for a in core_adapters() if a.owner_id == "db.prompts.primary")
    with open_recovery_validation(owner.owner_id, source, writable=False) as db:
        expected = db.execute("SELECT * FROM Prompts ORDER BY id").fetchall()
    candidate = tmp_path / "candidate.db"
    copyfile(source, candidate)
    assert validate_candidate(owner, candidate, Event(), migrate=True) == ()
    assert validation.validated_schema_version(owner, candidate, Event()) == 7
    assert source.read_bytes() == before
    with closing(sqlite3.connect(candidate)) as db:
        assert db.execute("SELECT * FROM Prompts ORDER BY id").fetchall() == expected
        assert db.execute(
            "SELECT count(*) FROM prompts_fts WHERE prompts_fts MATCH 'nebula'"
        ).fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM LocalPromptDrafts").fetchone() == (0,)
        db.execute(
            "INSERT INTO LocalPromptDrafts (content,created_at,updated_at) "
            "VALUES ('Retained draft','2026-09-29','2026-09-29')"
        )
        db.commit()
    assert validate_candidate(owner, candidate, Event(), migrate=False) == ()


@pytest.mark.parametrize("core_store", ["prompts-v5"], indirect=True)
@pytest.mark.parametrize("version", [4, 5])
def test_prompt_migration_rejects_extra_trigger_before_writing(core_store, version):  # noqa: F811
    _, path, store, db = core_store
    if version == 4:
        db.execute("DROP TABLE LocalPromptDrafts")
        db.execute("UPDATE schema_version SET version=4")
    db.execute(
        "CREATE TRIGGER surprise AFTER UPDATE ON schema_version "
        "BEGIN SELECT load_extension('hostile'); END"
    )
    db.commit()
    store.close()
    before = path.read_bytes()
    owner = next(a for a in core_adapters() if a.owner_id == "db.prompts.primary")
    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "unsupported_schema",
    )
    assert path.read_bytes() == before


@pytest.mark.parametrize("core_store", ["prompts-v5"], indirect=True)
@pytest.mark.parametrize("cancelled", [False, True])
def test_prompt_failed_migration_rolls_back_created_table(
    core_store,  # noqa: F811
    cancelled,
    monkeypatch,
):
    _, path, store, db = core_store
    db.execute("DROP TABLE LocalPromptDrafts")
    db.execute("UPDATE schema_version SET version=4")
    db.commit()
    store.close()
    cancel = Event()
    authorize = validation._Restrictions.authorize

    def refuse_index(self, action, first, second, database, source):
        if (
            action == sqlite3.SQLITE_CREATE_INDEX
            and first == "idx_local_prompt_drafts_updated"
        ):
            if cancelled:
                cancel.set()
            return sqlite3.SQLITE_DENY
        return authorize(self, action, first, second, database, source)

    monkeypatch.setattr(validation._Restrictions, "authorize", refuse_index)
    owner = next(a for a in core_adapters() if a.owner_id == "db.prompts.primary")
    assert validate_candidate(owner, path, cancel, migrate=True) == (
        "cancelled" if cancelled else "sqlite_validation_unavailable",
    )
    assert validation.validated_schema_version(owner, path, Event()) == 4
    assert owner.validate(path) == ()


@pytest.mark.parametrize(
    "sql",
    [
        "CREATE TRIGGER surprise AFTER UPDATE ON research_runs BEGIN SELECT writefile('sentinel','bad'); END",
        "CREATE VIEW surprise AS SELECT load_extension('hostile')",
        "CREATE VIRTUAL TABLE surprise USING fts5(content)",
        "CREATE TABLE surprise(x GENERATED ALWAYS AS (hostile(id)), id)",
    ],
)
def test_altered_valid_catalog_never_executes_schema(tmp_path, sql):
    owner, path = research_candidate(tmp_path)
    sentinel = tmp_path.parent / (tmp_path.name + "-sentinel")
    sentinel.write_bytes(b"preserved")
    with closing(sqlite3.connect(path)) as db:
        db.create_function(
            "hostile",
            1,
            lambda value: sentinel.write_bytes(b"changed"),
            deterministic=True,
        )
        db.execute(sql)
    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "unsupported_schema",
    )
    assert sentinel.read_bytes() == b"preserved"
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (0,)


@pytest.mark.parametrize(
    "sql",
    [
        "ATTACH ':memory:' AS surprise",
        "CREATE TABLE surprise(x)",
        "DELETE FROM research_runs",
        "PRAGMA writable_schema=ON",
        "PRAGMA trusted_schema=ON",
        "SELECT load_extension('surprise')",
        "SELECT writefile('outside','payload')",
    ],
)
def test_registered_seam_denies_side_effects_even_on_writable_candidate(tmp_path, sql):
    owner, path = research_candidate(tmp_path)
    with (
        open_recovery_validation(owner.owner_id, path, writable=True) as db,
        pytest.raises(sqlite3.Error),
    ):
        db.execute(sql)


def test_newer_schema_stamp_rejected(tmp_path):
    owner, path = research_candidate(tmp_path)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA user_version=999")
    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "unsupported_schema_version",
    )


def test_archive_cannot_supply_migration_authority(tmp_path):
    owner, path = research_candidate(tmp_path)

    class ForeignOwner:
        owner_id = owner.owner_id

        def schema_policy(self):
            return replace(
                owner.schema_policy(),
                migration_steps=((0, 1, ("DELETE FROM research_runs",)),),
            )

    assert validate_candidate(ForeignOwner(), path, Event(), migrate=True) == (
        "unsupported_schema_policy",
    )


def test_failed_installed_migration_rolls_back(tmp_path, monkeypatch):
    owner, path = research_candidate(tmp_path)
    authorize = validation._Restrictions.authorize
    count = 0

    def fail_late(self, action, first, second, database, source):
        nonlocal count
        if action == sqlite3.SQLITE_ALTER_TABLE:
            count += 1
            if count == 3:
                return sqlite3.SQLITE_DENY
        return authorize(self, action, first, second, database, source)

    monkeypatch.setattr(validation._Restrictions, "authorize", fail_late)
    assert validate_candidate(owner, path, Event(), migrate=True)
    assert count == 3
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (0,)
        assert "lease_owner" not in {
            r[1] for r in db.execute("PRAGMA table_info(research_runs)")
        }
        assert db.execute("SELECT query FROM research_runs").fetchall() == [("nebula",)]


def test_cancel_during_installed_migration_rolls_back(tmp_path, monkeypatch):
    owner, path = research_candidate(tmp_path)
    cancel = Event()
    authorize = validation._Restrictions.authorize
    alters = 0

    def cancel_late(self, action, first, second, database, source):
        nonlocal alters
        if action == sqlite3.SQLITE_ALTER_TABLE:
            alters += 1
            if alters == 3:
                cancel.set()
        return authorize(self, action, first, second, database, source)

    monkeypatch.setattr(validation._Restrictions, "authorize", cancel_late)
    assert validate_candidate(owner, path, cancel, migrate=True) == ("cancelled",)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (0,)
        assert "lease_owner" not in {
            r[1] for r in db.execute("PRAGMA table_info(research_runs)")
        }


def test_migration_never_reopens_candidate_unrestricted(tmp_path, monkeypatch):
    from tldw_chatbook.DB import private_sqlite

    owner, path = research_candidate(tmp_path)
    connector = private_sqlite._connect_registered_sqlite
    opened = []

    def record(owner_id, candidate, **kwargs):
        connection = connector(owner_id, candidate, **kwargs)
        if candidate != ":memory:":
            opened.append((owner_id, candidate, connection))
        return connection

    monkeypatch.setattr(private_sqlite, "_connect_registered_sqlite", record)
    assert validate_candidate(owner, path, Event(), migrate=True) == ()
    assert len(opened) == 1 and opened[0][:2] == ("recovery.validation", path)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0][2].execute("SELECT 1")


def watchlists_candidate(tmp_path, version, articles):
    from Tests.DB.fixtures.subscriptions_v3 import remove_clock_columns
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB

    path = tmp_path / "subscriptions.db"
    SubscriptionsDB(path).close()
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "INSERT INTO subscriptions(id,name,type,source) "
            "VALUES (1,'Feed','rss','https://example.invalid/feed')"
        )
        db.executemany(
            "INSERT INTO subscription_items(subscription_id,url,title,content_hash) "
            "VALUES (1,?,?,?)",
            (
                (f"https://example.invalid/{n}", f"Article {n}", f"{n:064x}")
                for n in range(articles)
            ),
        )
        if version == 3:
            remove_clock_columns(db)
            db.execute("UPDATE schema_version SET version=3")
        db.commit()
    return operational_adapter("subscriptions"), path


def record_progress(monkeypatch):
    """Return a list that grows by one for every progress interval validated."""
    progress = validation._Restrictions.progress
    ticks = []

    def recorded(self):
        ticks.append(None)
        return progress(self)

    monkeypatch.setattr(validation._Restrictions, "progress", recorded)
    return ticks


@pytest.mark.parametrize(
    ("version", "articles"),
    # A restore's scan costs about 110 steps per article, so the old fixed
    # budget of 5,000,000 refused a current file above about 45,400 articles,
    # and one needing an upgrade (source and final scans) above about 22,700.
    [(11, 52_000), (3, 26_000)],
)
def test_large_watchlists_backup_validates_and_restores(
    tmp_path, monkeypatch, version, articles
):
    from tldw_chatbook.Backup_Recovery.models import StorageItem

    owner, path = watchlists_candidate(tmp_path, version, articles)
    # What a backup runs on the copy it has just captured.
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT MAX(version) FROM schema_version").fetchone() == (
            version,
        )
        assert (
            _validate_sqlite(
                db,
                owner.versions,
                owner.schemas,
                version_query="SELECT MAX(version) FROM schema_version",
            )
            == ()
        )
    # What a restore runs on its staged copy.
    ticks = record_progress(monkeypatch)
    assert validate_candidate(owner, path, Event(), migrate=True) == ()
    # Otherwise the old fixed budget would have accepted this file as well.
    assert len(ticks) * validation._PROGRESS_INTERVAL > validation._STEP_BUDGET
    owner.relocate_restore(
        StorageItem(
            owner.owner_id, f"profile:kept:{owner.owner_id}", path, "included", ()
        ),
        path,
        {},
    )
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT MAX(version) FROM schema_version").fetchone() == (11,)
        assert db.execute("SELECT COUNT(*) FROM subscription_items").fetchone() == (
            articles,
        )


def test_step_allowance_follows_candidate_size_and_still_stops_a_runaway(tmp_path):
    allowed = {}
    for rows in (600, 6000):
        path = tmp_path / f"{rows}.db"
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE item(value TEXT)")
            db.executemany("INSERT INTO item VALUES (?)", [("x" * 100,)] * rows)
            db.commit()
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            restrictions = validation._restrict_connection(db)
            assert restrictions.step_limit == (
                validation._STEP_BUDGET
                + validation._STEPS_PER_BYTE * path.stat().st_size
            )
            with pytest.raises(sqlite3.OperationalError, match="interrupted"):
                db.execute(
                    "SELECT COUNT(*) FROM item a, item b, item c "
                    "WHERE a.rowid + b.rowid + c.rowid < 0"
                ).fetchone()
            assert restrictions.expired()
            # Stopped by the step limit, one progress call after reaching it.
            assert restrictions.steps == pytest.approx(
                restrictions.step_limit, abs=2 * validation._PROGRESS_INTERVAL
            )
            allowed[rows] = restrictions.step_limit
    assert allowed[600] < allowed[6000]


def test_each_upgrade_check_has_its_own_step_allowance(tmp_path, monkeypatch):
    owner, path = watchlists_candidate(tmp_path, 3, 1_500)
    second = tmp_path / "second.db"
    shutil.copy(path, second)
    ticks, costs, check = record_progress(monkeypatch), [], validation._check

    def measured(*args, **kwargs):
        before = len(ticks)
        try:
            return check(*args, **kwargs)
        finally:
            costs.append(len(ticks) - before)

    with monkeypatch.context() as patch:
        patch.setattr(validation, "_check", measured)
        assert validate_candidate(owner, path, Event(), migrate=True) == ()
    # Enough for the most expensive check, too little for all of them together.
    budget = max(costs) * 3 // 2
    assert sum(costs) > budget
    monkeypatch.setattr(validation, "_STEPS_PER_BYTE", 0)
    monkeypatch.setattr(
        validation, "_STEP_BUDGET", budget * validation._PROGRESS_INTERVAL
    )
    assert validate_candidate(owner, second, Event(), migrate=True) == ()


def test_forged_wal_size_cannot_raise_the_limits(tmp_path):
    owner, path = research_candidate(tmp_path)
    claimed = 0x7FFFFFF0
    main = bytearray(path.read_bytes())
    page_size = int.from_bytes(main[16:18], "big")
    main[18:20] = b"\x02\x02"  # The header's journal mode: WAL.
    path.write_bytes(main)
    page = main[:page_size]
    page[28:32] = claimed.to_bytes(4, "big")

    def checksum(data, first=0, second=0):
        words = struct.unpack(f"<{len(data) // 4}I", data)
        for one, two in zip(words[::2], words[1::2]):
            first = (first + one + second) & 0xFFFFFFFF
            second = (second + two + first) & 0xFFFFFFFF
        return first, second

    # One committed frame that replaces page 1 and claims a huge database.
    header = struct.pack(">6I", 0x377F0682, 3007000, page_size, 0, 0, 0)
    seed = checksum(header)
    frame = struct.pack(">2I", 1, claimed)
    signed = checksum(frame + page, *seed)
    wal = path.with_name(path.name + "-wal")
    wal.write_bytes(
        header
        + struct.pack(">2I", *seed)
        + frame
        + struct.pack(">4I", 0, 0, *signed)
        + page
    )
    stored = path.stat().st_size + wal.stat().st_size
    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "sqlite_sidecar_unsupported",
    )

    with open_recovery_validation(
        owner.owner_id, path, writable=True, with_restrictions=True
    ) as (db, restrictions):
        # SQLite itself believes the forged size.
        assert db.execute("PRAGMA page_count").fetchone() == (claimed,)
        assert restrictions.step_limit <= (
            validation._STEP_BUDGET + validation._STEPS_PER_BYTE * stored
        )
        assert restrictions.deadline - time.thread_time() <= (
            validation._SECONDS + validation._SECONDS_PER_BYTE * stored
        )


def test_candidate_journal_cannot_delete_another_file_or_be_replayed(tmp_path):
    owner, path = research_candidate(tmp_path)
    victim = tmp_path / "elsewhere.txt"
    victim.write_text("kept")
    content = path.read_bytes()
    page_size = int.from_bytes(content[16:18], "big")
    magic = bytes.fromhex("d9d505f920a163d7")
    # A hot journal that asks for a far larger file and names a super-journal,
    # which SQLite deletes when it replays the journal.
    header = struct.pack(">8s5I", magic, 0, 0, 20_000, 512, page_size)
    name = str(victim).encode()
    path.with_name(path.name + "-journal").write_bytes(
        header.ljust(512, b"\0")
        + struct.pack(">I", 0)
        + name
        + struct.pack(">2I", len(name), sum(name))
        + magic
    )

    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "sqlite_sidecar_unsupported",
    )
    with (
        pytest.raises(ValueError, match="sqlite_sidecar_unsupported"),
        open_recovery_validation(owner.owner_id, path, writable=True),
    ):
        pass
    assert victim.read_text() == "kept"
    assert path.read_bytes() == content


def test_readers_of_one_staged_chachanotes_file_validate_after_a_plain_read(tmp_path):
    """Staging validates the primary, then each owner that shares its file."""
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Study_Interop.recovery import recovery_adapters as study

    path = tmp_path / "ChaChaNotes.db"
    CharactersRAGDB(path, "recovery-fixture").close()
    primary = next(
        item for item in core_adapters() if item.owner_id == "db.chachanotes.primary"
    )
    assert validate_candidate(primary, path, Event(), migrate=True) == ()
    assert primary.validate(path) == ()
    # A plain read of a WAL-mode database leaves an empty WAL behind.
    assert path.with_name(path.name + "-wal").stat().st_size == 0
    for reader in study():
        assert validate_candidate(reader, path, Event(), migrate=True) == ()


def test_time_limit_counts_processor_time_not_waiting(monkeypatch):
    monkeypatch.setattr(validation, "_SECONDS", 0.2)
    with closing(sqlite3.connect(":memory:")) as db:
        restrictions = validation._Restrictions(db)
        time.sleep(0.4)  # A loaded machine: wall time passes, no work is done.
        assert not restrictions.expired()
        spent = time.thread_time() + 0.4
        while time.thread_time() < spent:
            pass
        assert restrictions.expired()


def test_sql_progress_budget_interrupts(tmp_path, monkeypatch):
    owner, path = research_candidate(tmp_path)
    monkeypatch.setattr(validation, "_STEP_BUDGET", 0)
    monkeypatch.setattr(validation, "_STEPS_PER_BYTE", 0)
    monkeypatch.setattr(validation, "_PROGRESS_INTERVAL", 1)
    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "sqlite_resource_limit",
    )


def test_cancelled_query_stops_without_migration(tmp_path, monkeypatch):
    owner, path = research_candidate(tmp_path)
    cancel = Event()
    progress = validation._Restrictions.progress

    def cancel_on_progress(self):
        cancel.set()
        return progress(self)

    monkeypatch.setattr(validation, "_PROGRESS_INTERVAL", 1)
    monkeypatch.setattr(validation._Restrictions, "progress", cancel_on_progress)
    assert validate_candidate(owner, path, cancel, migrate=True) == ("cancelled",)


def test_extension_restrictions_without_optional_enable_method(tmp_path, monkeypatch):
    from tldw_chatbook.DB import private_sqlite

    owner, path = research_candidate(tmp_path)
    connector = private_sqlite._connect_registered_sqlite

    class MissingOptionalMethod:
        def __init__(self, connection):
            self.connection = connection
            enable_extensions = getattr(connection, "enable_load_extension", None)
            if enable_extensions is None:
                connection.setconfig(
                    sqlite3.SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION, True
                )
            else:
                enable_extensions(True)
            assert connection.getconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION)

        def __getattr__(self, name):
            if name == "enable_load_extension":
                raise AttributeError(name)
            return getattr(self.connection, name)

    monkeypatch.setattr(
        private_sqlite,
        "_connect_registered_sqlite",
        lambda *a, **kw: MissingOptionalMethod(connector(*a, **kw)),
    )
    assert validate_candidate(owner, path, Event(), migrate=True) == ()
    with open_recovery_validation(owner.owner_id, path, writable=False) as connection:
        assert (
            connection.getconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION) is False
        )
        with pytest.raises(sqlite3.OperationalError, match="not authorized"):
            connection.execute("SELECT load_extension('surprise')")
        # Verify the configuration itself also refuses loading, apart from the authorizer.
        connection.set_authorizer(None)
        with pytest.raises(sqlite3.OperationalError, match="not authorized"):
            connection.execute("SELECT load_extension('surprise')")


@pytest.mark.parametrize(
    "failure",
    [
        "missing_setconfig",
        "missing_getconfig",
        "failed_setconfig",
        "failed_getconfig",
        "inert_setconfig",
        "false_lookalike",
        "missing_option",
    ],
)
def test_extension_config_fallback_fails_closed(monkeypatch, failure):
    option = sqlite3.SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION

    class BrokenConfiguration:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            if name == "enable_load_extension":
                raise AttributeError(name)
            return getattr(self.connection, name)

        def setconfig(self, *args):
            if failure == "missing_setconfig":
                raise AttributeError("setconfig")
            if failure == "failed_setconfig":
                raise NotImplementedError
            if failure != "inert_setconfig":
                self.connection.setconfig(*args)

        def getconfig(self, *args):
            if failure == "missing_getconfig":
                raise AttributeError("getconfig")
            if failure == "failed_getconfig":
                raise sqlite3.OperationalError
            if failure == "false_lookalike":
                return 0
            return self.connection.getconfig(*args)

    with closing(sqlite3.connect(":memory:")) as connection:
        connection.setconfig(option, True)
        if failure == "missing_option":
            monkeypatch.delattr(sqlite3, "SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION")
        with pytest.raises(ValueError, match="^sqlite_security_unavailable$"):
            validation._restrict_connection(BrokenConfiguration(connection))


@pytest.mark.parametrize(
    "missing",
    [
        "enable_load_extension",
        "setlimit",
        "getlimit",
        "set_authorizer",
        "set_progress_handler",
    ],
)
def test_missing_security_primitive_fails_closed(tmp_path, monkeypatch, missing):
    from tldw_chatbook.DB import private_sqlite

    owner, path = research_candidate(tmp_path)
    connector = private_sqlite._connect_registered_sqlite

    class MissingPrimitive:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            if name == missing or (
                missing == "enable_load_extension"
                and name in {"setconfig", "getconfig"}
            ):
                raise AttributeError(name)
            return getattr(self.connection, name)

    monkeypatch.setattr(
        private_sqlite,
        "_connect_registered_sqlite",
        lambda *a, **kw: MissingPrimitive(connector(*a, **kw)),
    )
    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "sqlite_security_unavailable",
    )


def test_observed_schema_version_preserves_historical_layout(tmp_path):
    owner, path = research_candidate(tmp_path)
    assert validation.validated_schema_version(owner, path, Event()) == 0
    assert validate_candidate(owner, path, Event(), migrate=True) == ()
    assert validation.validated_schema_version(owner, path, Event()) == 1


@pytest.fixture
def native_rag_indexing_candidate(tmp_path):
    """Populate the installed tracking writer without a model or vector engine."""
    from datetime import UTC, datetime

    from tldw_chatbook.Backup_Recovery.rag_indexing import recovery_adapters
    from tldw_chatbook.DB.RAG_Indexing_DB import RAGIndexingDB

    path = tmp_path / "rag-indexing.db"
    store = RAGIndexingDB(path)
    try:
        store.mark_item_indexed(
            "retained-note",
            "note",
            datetime(2026, 9, 7, tzinfo=UTC),
            chunk_count=3,
            metadata={"collection": "retained_notes"},
        )
        store.update_collection_state("retained_notes", 1, 1)
        store.store_cached_embeddings("fixture-model", [("a" * 64, [0.25, 0.5])])
        expected = store.get_indexed_item_info("retained-note", "note")
    finally:
        store.close()
    return recovery_adapters()[0], path, expected


@pytest.mark.parametrize("migrate", [False, True])
@pytest.mark.parametrize(("version", "has_cache"), [(0, False), (0, True), (1, True)])
def test_native_rag_indexing_schema_survives_restricted_validation(
    native_rag_indexing_candidate, migrate, version, has_cache
):
    from tldw_chatbook.DB.RAG_Indexing_DB import RAGIndexingDB

    owner, path, expected = native_rag_indexing_candidate
    if version == 0:
        with closing(sqlite3.connect(path)) as db:
            db.execute("DROP TABLE projection_items")
            if not has_cache:
                db.execute("DROP TABLE embedding_cache")
            db.execute("PRAGMA user_version = 0")
            db.commit()
    before = path.read_bytes()
    with closing(sqlite3.connect(path)) as db:
        before_catalog = tuple(
            db.execute(
                "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name"
            )
        )
    assert validate_candidate(owner, path, Event(), migrate=migrate) == ()
    assert validation.validated_schema_version(owner, path, Event()) == (
        1 if migrate else version
    )
    expected_schema_index = 2 if version == 1 else (1 if has_cache else 0)
    assert (
        tuple(row[3] for row in before_catalog if row[3] is not None)
        == owner.schema_policy().schema_sql[expected_schema_index][1]
    )
    if not migrate or version == 1:
        assert path.read_bytes() == before
        with closing(sqlite3.connect(path)) as db:
            assert (
                tuple(
                    db.execute(
                        "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name"
                    )
                )
                == before_catalog
            )
    store = RAGIndexingDB(path)
    try:
        assert store.get_indexed_item_info("retained-note", "note") == expected
        if has_cache:
            assert store.get_cached_embeddings("fixture-model", ["a" * 64]) == {
                "a" * 64: [0.25, 0.5]
            }
    finally:
        store.close()


def test_native_rag_indexing_uninstalled_schema_is_refused(
    native_rag_indexing_candidate,
):
    owner, path, _ = native_rag_indexing_candidate
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE uninstalled_payload(value TEXT)")
        db.commit()
    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "unsupported_schema",
    )


def test_native_rag_indexing_cannot_supply_foreign_policy(
    native_rag_indexing_candidate,
):
    owner, path, _ = native_rag_indexing_candidate

    class ForeignOwner:
        owner_id = owner.owner_id

        def schema_policy(self):
            return replace(
                owner.schema_policy(),
                migration_steps=((0, 1, ("DELETE FROM indexed_items",)),),
            )

    assert validate_candidate(ForeignOwner(), path, Event(), migrate=True) == (
        "unsupported_schema_policy",
    )


def test_prompt_v5_to_current_recovery_migration_preserves_rows(tmp_path, monkeypatch):
    from tldw_chatbook.DB.Prompts_DB import PromptsDatabase

    path = tmp_path / "v5.db"
    with monkeypatch.context() as patch:
        patch.setattr(PromptsDatabase, "_CURRENT_SCHEMA_VERSION", 5)
        db = PromptsDatabase(path, "recovery-test")
        db.add_prompt("old", None, None, user_prompt="nebula", keywords=["tag"])
        db.get_connection().execute(
            "UPDATE sqlite_sequence SET seq=50 WHERE name='Prompts'"
        )
        db.get_connection().commit()
        db.close()
    with closing(sqlite3.connect(path)) as conn:
        old = conn.execute("SELECT * FROM Prompts").fetchall()
        links = conn.execute("SELECT * FROM PromptKeywordLinks").fetchall()
        history = conn.execute("SELECT * FROM sync_log ORDER BY change_id").fetchall()
    owner = next(a for a in core_adapters() if a.owner_id == "db.prompts.primary")
    assert max(owner.schema_policy().versions) == PromptsDatabase._CURRENT_SCHEMA_VERSION
    assert validate_candidate(owner, path, Event(), migrate=True) == ()
    assert validation.validated_schema_version(owner, path, Event()) == PromptsDatabase._CURRENT_SCHEMA_VERSION
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute(
            "SELECT seq FROM sqlite_sequence WHERE name='Prompts'"
        ).fetchone() == (50,)
        assert conn.execute("SELECT * FROM Prompts").fetchall() == old
        assert conn.execute("SELECT * FROM PromptKeywordLinks").fetchall() == links
        assert (
            conn.execute("SELECT * FROM sync_log ORDER BY change_id").fetchall()
            == history
        )
        assert conn.execute(
            "SELECT count(*) FROM prompts_fts WHERE prompts_fts MATCH 'nebula'"
        ).fetchone() == (1,)
    assert validate_candidate(owner, path, Event(), migrate=False) == ()


def test_prompt_v6_recovery_migration_denial_rolls_back(tmp_path, monkeypatch):
    from tldw_chatbook.DB.Prompts_DB import PromptsDatabase

    path = tmp_path / "v5-denied.db"
    with monkeypatch.context() as patch:
        patch.setattr(PromptsDatabase, "_CURRENT_SCHEMA_VERSION", 5)
        db = PromptsDatabase(path, "recovery-test")
        db.add_prompt("old", None, None, user_prompt="keep")
        db.close()
    authorize = validation._Restrictions.authorize

    def refuse_rebuild(self, action, first, second, database, source):
        if action == sqlite3.SQLITE_DROP_TABLE and first == "Prompts":
            return sqlite3.SQLITE_DENY
        return authorize(self, action, first, second, database, source)

    monkeypatch.setattr(validation._Restrictions, "authorize", refuse_rebuild)
    owner = next(a for a in core_adapters() if a.owner_id == "db.prompts.primary")
    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "sqlite_validation_unavailable",
    )
    assert validation.validated_schema_version(owner, path, Event()) == 5
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT name, user_prompt FROM Prompts").fetchall() == [
            ("old", "keep")
        ]
        assert (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE name='Prompts_mixin_migration'"
            ).fetchall()
            == []
        )


def _old_sqlite(monkeypatch, info=(3, 40, 1)):
    """TASK-42546: stand in for an SQLite too old for trusted_schema=OFF."""
    monkeypatch.setattr(sqlite3, "sqlite_version_info", info)
    monkeypatch.setattr(sqlite3, "sqlite_version", ".".join(map(str, info)))


@pytest.mark.parametrize(
    ("info", "refused"), [((3, 40, 1), True), ((3, 41, 0), False)]
)
def test_backup_and_replace_capability_refuse_sqlite_before_3_41(
    monkeypatch, tmp_path, info, refused
):
    from tldw_chatbook.Backup_Recovery import qualification

    _old_sqlite(monkeypatch, info)
    verdict = qualification._release_for_roots(
        "complete_capture", product_roots=(tmp_path,), admission_roots=(tmp_path,)
    )
    assert (verdict == (False, "sqlite_version_unsupported")) is refused


def test_isolated_restore_refuses_sqlite_before_3_41_without_starting(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.Backup_Recovery.restore_plan import RestorePlan

    _old_sqlite(monkeypatch)
    service = RecoveryService(tmp_path / "control")
    try:
        monkeypatch.setattr(
            service, "inspection", lambda _id: SimpleNamespace(digest="d")
        )
        plan = RestorePlan("d", "isolated", (), (), (), "fingerprint")
        with pytest.raises(ValueError, match="^sqlite_version_unsupported$"):
            service.start_restore("inspection", plan)
        assert service._futures == {}
    finally:
        service.close()


@pytest.mark.parametrize(
    ("info", "issue"),
    [((3, 40, 1), "sqlite_version_unsupported"), ((3, 41, 0), "sqlite_security_unavailable")],
)
def test_validation_names_the_sqlite_version_not_a_security_refusal(
    monkeypatch, tmp_path, info, issue
):
    owner, path = research_candidate(tmp_path)

    def refuse(connection, cancel=None):
        # What _restrict_connection raises on 3.40.1 for a JSON schema.
        raise ValueError("sqlite_security_unavailable")

    monkeypatch.setattr(validation, "_restrict_connection", refuse)
    _old_sqlite(monkeypatch, info)
    assert validate_candidate(owner, path, Event(), migrate=False) == (issue,)


def test_sqlite_version_refusal_names_found_and_needed_versions(monkeypatch):
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        issue_code,
        issue_message,
    )

    _old_sqlite(monkeypatch)
    code = issue_code(ValueError("sqlite_version_unsupported"), kind="backup")
    assert code == "sqlite_version_unsupported"
    message = issue_message(code)
    assert "SQLite 3.41.0 or newer" in message
    assert "uses SQLite 3.40.1" in message
    assert 'the "Local backup and recovery" guide' in message


@pytest.mark.parametrize("review", ["groups", "restore", "rollback", "backup"])
def test_reviews_refuse_sqlite_before_3_41_before_reading_anything(
    monkeypatch, tmp_path, review
):
    """Each review reads the live databases first, which 3.40 cannot validate."""
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    _old_sqlite(monkeypatch)
    service = RecoveryService(tmp_path / "control")

    def no_reads(*_args, **_kwargs):
        raise AssertionError("read before the SQLite check")

    try:
        monkeypatch.setattr(service, "inspection", no_reads)
        monkeypatch.setattr(service, "preview_backup", no_reads)
        calls = {
            "groups": lambda: service.restore_group_requirements("inspection"),
            "restore": lambda: service.preview_restore("inspection", mode="isolated"),
            "rollback": lambda: service.start_rollback_preview(
                "copy", old_password=b"x", target=None
            ),
            "backup": lambda: service.preview_backup_details(
                (), options={}, destination=tmp_path / "out.tldw-backup.zip"
            ),
        }
        with pytest.raises(ValueError, match="^sqlite_version_unsupported$"):
            calls[review]()
        assert service._futures == {}
    finally:
        service.close()


@pytest.mark.parametrize(
    ("info", "reason"),
    [
        ((3, 40, 1), "sqlite_version_unsupported"),
        ((3, 41, 0), "rollback_dependency_selection_required"),
    ],
)
def test_replace_names_old_sqlite_before_safety_copy_selection(
    monkeypatch, tmp_path, info, reason
):
    from tldw_chatbook.Backup_Recovery import qualification, restore_plan
    from tldw_chatbook.Backup_Recovery.restore_plan import RestorePlan

    _old_sqlite(monkeypatch, info)
    monkeypatch.setattr(
        restore_plan, "required_rollback_dependencies", lambda _plan: ("copy",)
    )
    plan = RestorePlan("d", "replace", (), (), (), "fingerprint", target=object())
    assert qualification.replacement_capability(
        plan, control_root=tmp_path / "control"
    ) == (False, reason)


def test_recovery_cli_restore_names_both_sqlite_versions(monkeypatch, tmp_path):
    import contextlib
    import io

    from tldw_chatbook.Backup_Recovery import launcher
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    _old_sqlite(monkeypatch)
    monkeypatch.setattr(launcher, "_inspect", lambda *_a, **_k: "inspection")
    monkeypatch.setattr(RecoveryService, "summary", lambda _self, _id: {})
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = launcher.recovery_main(
            [
                "--control-root",
                str(tmp_path / "control"),
                "restore",
                str(tmp_path / "backup.zip"),
                "--isolated",
            ]
        )
    shown = output.getvalue()
    assert result == 1, shown
    assert "Recovery refused: sqlite_version_unsupported\n" in shown, shown
    assert "need SQLite 3.41.0 or newer" in shown, shown
    assert "uses SQLite 3.40.1" in shown, shown


async def test_rollback_review_says_why_replacement_is_unavailable(
    monkeypatch, tmp_path
):
    """The rollback review's Availability line names the reason, as Replace does."""
    from types import SimpleNamespace

    from textual.widgets import Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    _old_sqlite(monkeypatch)
    service = RecoveryService(tmp_path / "control")

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service, config_paths=()))

    try:
        app = Harness()
        async with app.run_test(size=(100, 36)) as pilot:
            await pilot.click("#backup-open-copies")
            await pilot.pause()
            screen = app.screen
            screen._rollback_copy_id = "copy-1"
            plan = SimpleNamespace(restore=(), retire=(), preserve=(), issues=())
            screen._rollback_ready(
                screen._revision,
                "copy-1",
                plan,
                None,
                availability=(False, "sqlite_version_unsupported"),
            )
            await pilot.pause()
            text = str(screen.query_one("#backup-later-preview", Static).render())
            assert "Availability: unavailable (sqlite_version_unsupported)" in text
            assert "need SQLite 3.41.0 or newer" in text, text
            assert screen.query_one("#backup-later-start").disabled
    finally:
        service.close()


@pytest.mark.parametrize("migrate", [False, True])
def test_legacy_rag_indexing_schema_zero_remains_exact_and_unchanged(tmp_path, migrate):
    from tldw_chatbook.Backup_Recovery.rag_indexing import recovery_adapters

    owner = recovery_adapters()[0]
    path = tmp_path / "legacy-rag.db"
    legacy = owner.schema_policy().schema_sql[0]
    assert legacy[0] == 0
    assert len(legacy[1]) == 5
    with closing(sqlite3.connect(path)) as db:
        for sql in sorted(
            legacy[1], key=lambda sql: not sql.startswith("CREATE TABLE")
        ):
            db.execute(sql)
        db.execute(
            "INSERT INTO collection_state(collection_name, total_items, indexed_items) VALUES ('kept', 3, 2)"
        )
        db.commit()
    before = path.read_bytes()
    assert validate_candidate(owner, path, Event(), migrate=migrate) == ()
    assert validation.validated_schema_version(owner, path, Event()) == (
        1 if migrate else 0
    )
    if not migrate:
        assert path.read_bytes() == before
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(
            "SELECT collection_name, total_items, indexed_items FROM collection_state"
        ).fetchall() == [("kept", 3, 2)]
        assert (
            db.execute(
                "SELECT name FROM sqlite_schema WHERE name='embedding_cache'"
            ).fetchall()
            == ([("embedding_cache",)] if migrate else [])
        )


@pytest.mark.parametrize(
    "damage",
    [
        "DROP INDEX idx_embedding_cache_created",
        "ALTER TABLE embedding_cache ADD COLUMN uninstalled TEXT",
    ],
)
def test_native_rag_indexing_cache_variant_remains_closed_world(
    native_rag_indexing_candidate, damage
):
    owner, path, _ = native_rag_indexing_candidate
    with closing(sqlite3.connect(path)) as db:
        db.execute(damage)
        db.commit()
    before = path.read_bytes()
    assert validate_candidate(owner, path, Event(), migrate=True) == (
        "unsupported_schema",
    )
    assert path.read_bytes() == before
