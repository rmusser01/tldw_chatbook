"""Detached import validates acquired bytes without opening historical paths."""

import importlib
import json
import shutil
import sqlite3
import zipfile
from pathlib import Path
from threading import Event

import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    import tempfile

    home = tmp_path / "recovery-home"
    config = home / ".config" / "tldw_cli" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text("")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config))
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.null.Keyring")
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    for name in ("TEMP", "TMP", "TMPDIR"):
        monkeypatch.setenv(name, str(temporary))


def _layout():
    return importlib.import_module("tldw_chatbook.Backup_Recovery.detached_layout")


def _research(path):
    from tldw_chatbook.Research_Interop.recovery import recovery_adapters

    owner = recovery_adapters()[0]
    with sqlite3.connect(path) as connection:
        for statement in owner.schema_policy().schema_sql[0][1]:
            if not statement.startswith("CREATE TABLE sqlite_sequence"):
                connection.execute(statement)
        connection.execute(
            "INSERT INTO research_runs(id,query,created_at,updated_at) VALUES ('kept','nebula','now','now')"
        )
    return owner


def test_normalization_retains_committed_wal_and_leaves_acquired_set_unchanged(
    tmp_path,
):
    source = tmp_path / "source.sqlite"
    owner = _research(source)
    connection = sqlite3.connect(source)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA wal_autocheckpoint=0")
    connection.execute("UPDATE research_runs SET query='committed WAL'")
    connection.commit()
    acquired = tmp_path / "acquired.sqlite"
    for suffix in ("", "-wal", "-shm"):
        shutil.copyfile(Path(str(source) + suffix), Path(str(acquired) + suffix))
    connection.close()
    before = {p: p.read_bytes() for p in tmp_path.glob("acquired.sqlite*")}
    normalized = tmp_path / "normalized.sqlite"

    _layout()._normalize_sqlite(owner, acquired, normalized, Event())

    with sqlite3.connect(normalized) as restored:
        assert restored.execute("SELECT query FROM research_runs").fetchone() == (
            "committed WAL",
        )
    assert all(path.read_bytes() == data for path, data in before.items())
    assert not Path(str(normalized) + "-wal").exists()


@pytest.mark.parametrize("damage", ["rollback", "wal"])
def test_normalization_refuses_ambiguous_or_damaged_sidecars(tmp_path, damage):
    source = tmp_path / "source.sqlite"
    owner = _research(source)
    Path(str(source) + ("-journal" if damage == "rollback" else "-wal")).write_bytes(
        b"damaged"
    )
    with pytest.raises(ValueError, match="detached_sqlite"):
        _layout()._normalize_sqlite(owner, source, tmp_path / "normalized", Event())


def test_unknown_durable_file_refuses_before_packaging(tmp_path):
    source = tmp_path / "Data"
    config = source / "home" / ".config" / "tldw_cli" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text('[general]\nusers_name="fixture"\n')
    (source / "portable-location.json").write_text(
        json.dumps({"version": 1, "root": str(tmp_path / "original-unavailable")})
    )
    root = source / "home" / ".local" / "share" / "tldw_cli" / "fixture"
    root.mkdir(parents=True)
    (root / "unknown-durable.bin").write_bytes(b"must remain visible")
    with pytest.raises(ValueError, match="detached_unknown_content"):
        _layout().produce_detached_archive(source, tmp_path / "work", Event())


def _installed_database(owner, path):
    policy = owner.schema_policy()
    version, statements = policy.schema_sql[0]
    with sqlite3.connect(path) as connection:
        from tldw_chatbook.DB.canvas_payload_validation import (
            install_canvas_revision_payload_validator,
        )

        install_canvas_revision_payload_validator(connection)
        for statement in sorted(
            statements,
            key=lambda sql: (
                0 if sql.startswith(("CREATE TABLE", "CREATE VIRTUAL TABLE")) else 1
            ),
        ):
            if statement.startswith("CREATE TABLE sqlite_sequence"):
                continue
            try:
                connection.execute(statement)
            except sqlite3.OperationalError as error:
                if "already exists" not in str(error):
                    raise
        if owner.owner_id == "db.chachanotes.primary":
            connection.execute(
                "INSERT INTO db_schema_version(schema_name,version) VALUES ('rag_char_chat_schema',?)",
                (version,),
            )
            connection.execute(
                "INSERT INTO notes(id,title,content) VALUES ('kept','Nebula','Copied note')"
            )
            connection.execute(
                "INSERT INTO conversations(id,root_id,title,client_id) VALUES ('chat','chat','Copied chat','fixture')"
            )
        elif owner.owner_id.startswith("tts."):
            connection.execute(f"PRAGMA user_version={version}")
        else:
            connection.execute(
                "INSERT INTO schema_version(version) VALUES (?)", (version,)
            )


def _base_profile(tmp_path, *, core_owners=None):
    from tldw_chatbook.DB.recovery_core import core_adapters

    source = tmp_path / "Data"
    config = source / "home" / ".config" / "tldw_cli" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text(
        '[general]\nusers_name="fixture"\n[api_settings.openai]\napi_key="synthetic-secret"\n'
    )
    old = tmp_path / "original-unavailable"
    (source / "portable-location.json").write_text(
        json.dumps({"version": 1, "root": str(old)})
    )
    root = source / "home" / ".local" / "share" / "tldw_cli" / "fixture"
    root.mkdir(parents=True)
    from tldw_chatbook.Backup_Recovery.profile_paths import database_leaf

    for owner in core_adapters():
        if core_owners is not None and owner.owner_id not in core_owners:
            continue
        _installed_database(owner, root / database_leaf(owner.setting_name))
    (root / "chat_dicts").mkdir()
    (root / "chat_dicts" / "sample.txt").write_text("representative owned definition")
    return source, root, old


def test_complete_base_payload_forms_partial_archive_without_credentials(
    tmp_path, monkeypatch
):
    source, _root, old = _base_profile(tmp_path)
    original_stat = Path.stat

    def no_old_target(path, *args, **kwargs):
        assert not path.is_relative_to(old), "historical path was observed"
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", no_old_target)
    before = {path: path.read_bytes() for path in source.rglob("*") if path.is_file()}
    result = _layout().produce_detached_archive(
        source.absolute(), (tmp_path / "work").absolute(), Event()
    )
    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["consistency"] == "partial"
        assert manifest["credential_policy"] == "exclude"
        owners = {row["owner_id"] for row in manifest["files"]}
        assert {
            "config",
            "db.chachanotes.primary",
            "db.media.primary",
            "db.prompts.primary",
            "db.library_collections",
            "chat.dictionaries",
        } <= owners
        config = next(row for row in manifest["files"] if row["owner_id"] == "config")
        assert b"synthetic-secret" not in archive.read(config["payload"])
        notes = next(
            row
            for row in manifest["files"]
            if row["owner_id"] == "db.chachanotes.primary"
        )
        restored = tmp_path / "restored.sqlite"
        restored.write_bytes(archive.read(notes["payload"]))
    with sqlite3.connect(restored) as connection:
        assert connection.execute(
            "SELECT content FROM notes WHERE id='kept'"
        ).fetchone() == ("Copied note",)
        assert connection.execute(
            "SELECT title FROM conversations WHERE id='chat'"
        ).fetchone() == ("Copied chat",)
    assert all(path.read_bytes() == raw for path, raw in before.items())
    assert any("credentials" in line.lower() for line in result.review_lines)
    from tldw_chatbook.Backup_Recovery.archive_reader import acquire
    from tldw_chatbook.Backup_Recovery.destinations import resolve_destinations
    from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits

    sealed = acquire(
        result.archive, tmp_path / "inspection", ArchiveLimits(), None, Event()
    )
    profile = manifest["profile_ids"][0]
    plan = resolve_destinations(
        sealed,
        mode="isolated",
        profile_bases={profile: tmp_path / "restored-profile"},
        external_destinations={},
        target=None,
        profile_names={profile: "Restored"},
    )
    assert plan.mode == "isolated"
    assert len(plan.restore) >= len(manifest["files"])


def test_external_database_selector_refuses_without_observing_target(
    tmp_path, monkeypatch
):
    source, _root, _old = _base_profile(tmp_path)
    config = source / "home" / ".config" / "tldw_cli" / "config.toml"
    with config.open("a") as stream:
        stream.write(
            "[database]\nchachanotes_db_path="
            + json.dumps(str(tmp_path / "external" / "private.db"))
            + "\n"
        )
    with pytest.raises(ValueError, match="detached_external_storage_unsupported"):
        _layout().produce_detached_archive(
            source.absolute(), (tmp_path / "work").absolute(), Event()
        )


@pytest.mark.parametrize("tampered", [False, True, "unlisted_reference"])
def test_only_exact_installed_builtin_asset_support_is_imported(tmp_path, tampered):
    source, root, _old = _base_profile(tmp_path)
    assets = Path(__file__).parents[2] / "tldw_chatbook" / "assets"
    asset = json.loads(
        (assets / "characters/samira/visual_identity_pack.json").read_text()
    )["assets"][0]
    if tampered == "unlisted_reference":
        import hashlib

        license_file = assets / "characters/samira/ASSET_LICENSE.md"
        asset = {
            **asset,
            "storage_relpath": "characters/samira/ASSET_LICENSE.md",
            "bytes": license_file.stat().st_size,
            "sha256": hashlib.sha256(license_file.read_bytes()).hexdigest(),
        }
    digest = "0" * 64 if tampered else asset["sha256"]
    if tampered == "unlisted_reference":
        digest = asset["sha256"]
    with sqlite3.connect(root / "tldw_chatbook_ChaChaNotes.db") as connection:
        connection.execute(
            "INSERT INTO visual_identity_packs(id,owner_user_id,title,source_kind) VALUES (1,0,'Bundled','builtin')"
        )
        connection.execute(
            "INSERT INTO visual_identity_pack_versions(id,pack_id,owner_user_id,version_number,manifest_json) VALUES (1,1,0,1,'{}')"
        )
        connection.execute(
            "INSERT INTO visual_identity_assets(owner_user_id,pack_id,pack_version_id,expression_key,source_filename,storage_relpath,content_type,bytes,sha256,width,height) VALUES (0,1,1,?,?,?,?,?,?,?,?)",
            (
                asset["expression_key"],
                "asset.webp",
                asset["storage_relpath"],
                asset["content_type"],
                asset["bytes"],
                digest,
                asset["width"],
                asset["height"],
            ),
        )
    if tampered:
        with pytest.raises(
            ValueError,
            match="detached_owner_unavailable:persona.visual_identity_builtin",
        ):
            _layout().produce_detached_archive(
                source.absolute(), (tmp_path / "work").absolute(), Event()
            )
        return
    result = _layout().produce_detached_archive(
        source.absolute(), (tmp_path / "work").absolute(), Event()
    )
    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        included = [
            row
            for row in manifest["files"]
            if row["owner_id"] == "persona.visual_identity_builtin"
        ]
        assert len(included) == 1
        assert included[0]["sha256"] == asset["sha256"]
    assert any("installed" in line.lower() for line in result.review_lines)


def test_external_workspace_metadata_remains_inert_without_target_io(
    tmp_path, monkeypatch
):
    source, root, old = _base_profile(tmp_path)
    from tldw_chatbook.DB.recovery_operations import recovery_adapters

    owner = next(
        owner for owner in recovery_adapters() if owner.owner_id == "db.workspaces"
    )
    workspace = root / "tldw_chatbook_workspaces.db"
    _installed_database(owner, workspace)
    locator = str(old / "external-workspace")
    with sqlite3.connect(workspace) as connection:
        connection.execute(
            "INSERT INTO workspace_records(workspace_id,name,description,authority,sync_status,active,archived,created_at,updated_at) VALUES ('workspace','Retained','','local','local',0,0,'now','now')"
        )
        connection.execute(
            "INSERT INTO workspace_runtime_bindings(binding_id,workspace_id,binding_kind,label,locator,status,metadata_json,created_at,updated_at) VALUES ('binding','workspace','local_filesystem','External',?,'available','{}','now','now')",
            (locator,),
        )
    original_stat = Path.stat

    def no_old_target(path, *args, **kwargs):
        assert not path.is_relative_to(old), "historical workspace was observed"
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", no_old_target)
    result = _layout().produce_detached_archive(
        source.absolute(), (tmp_path / "work").absolute(), Event()
    )
    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        payload = next(
            row for row in manifest["files"] if row["owner_id"] == "db.workspaces"
        )
        detached = tmp_path / "workspace-copy.sqlite"
        detached.write_bytes(archive.read(payload["payload"]))
    with sqlite3.connect(detached) as connection:
        assert connection.execute(
            "SELECT locator FROM workspace_runtime_bindings"
        ).fetchone() == (locator,)


def test_uninstalled_sqlite_trigger_refuses_before_archive_publication(tmp_path):
    source = tmp_path / "source.sqlite"
    owner = _research(source)
    with sqlite3.connect(source) as connection:
        connection.execute(
            "CREATE TRIGGER injected AFTER UPDATE ON research_runs BEGIN SELECT load_extension('never'); END"
        )
    with pytest.raises(ValueError, match="unsupported_schema"):
        _layout()._normalize_sqlite(
            owner, source, tmp_path / "normalized.sqlite", Event()
        )
    assert not (tmp_path / "normalized.sqlite").exists()


def test_missing_explicit_custom_store_is_never_replaced_with_an_empty_default(
    tmp_path,
):
    source, _root, old = _base_profile(tmp_path)
    config = source / "home" / ".config" / "tldw_cli" / "config.toml"
    with config.open("a") as stream:
        stream.write(
            "[database]\nresearch_db_path="
            + json.dumps(str(old / "Data" / "custom" / "missing.sqlite"))
            + "\n"
        )
    with pytest.raises(ValueError, match="detached_required_database_missing"):
        _layout().produce_detached_archive(
            source.absolute(), (tmp_path / "work").absolute(), Event()
        )


def test_the_record_of_an_unfinished_model_install_is_captured(tmp_path):
    """TASK-45163: like the active selector, it is state the store owns."""
    source, root, _old = _base_profile(tmp_path)
    record = root / "models" / "managed" / "unfinished" / "parakeet-v2.json"
    record.parent.mkdir(parents=True)
    record.write_text('{"schema_version": 1}', encoding="utf-8")
    result = _layout().produce_detached_archive(
        source.absolute(), (tmp_path / "work").absolute(), Event()
    )
    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        captured = [
            archive.read(row["payload"])
            for row in manifest["files"]
            if row["owner_id"] == "models.artifacts"
        ]
    assert captured == [record.read_bytes()]


@pytest.mark.parametrize("populated", [False, True])
def test_only_empty_installed_embedding_cache_scaffold_is_excluded(tmp_path, populated):
    source, root, _old = _base_profile(tmp_path)
    cache = root / "models" / "embeddings"
    cache.mkdir(parents=True)
    if populated:
        (cache / "unqualified.bin").write_bytes(b"must not disappear")
        with pytest.raises(
            ValueError, match="detached_owner_unavailable:models.artifacts"
        ):
            _layout().produce_detached_archive(
                source.absolute(), (tmp_path / "work").absolute(), Event()
            )
        assert (cache / "unqualified.bin").read_bytes() == b"must not disappear"
        return
    result = _layout().produce_detached_archive(
        source.absolute(), (tmp_path / "work").absolute(), Event()
    )
    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert not any(
            row["relative_path"].startswith("embeddings/") for row in manifest["files"]
        )


@pytest.mark.parametrize("artifact", ["notes_sync", "video_capacity", "logs"])
def test_installed_device_and_diagnostic_files_keep_their_exact_exclusions(
    tmp_path, artifact
):
    source, root, _old = _base_profile(tmp_path)
    if artifact == "notes_sync":
        paths = [
            Path(str(root / "tldw_chatbook_notes_sync_state.db") + suffix)
            for suffix in ("", "-wal", "-shm", "-journal")
        ]
        for path in paths:
            path.write_bytes(b"retained device-only evidence")
        excluded_owner = "notes.sync_state"
    elif artifact == "video_capacity":
        path = root / ".generated_videos.capacity.lock"
        path.write_bytes(b"")
        paths = [path]
        excluded_owner = "generation.assets"
    else:
        config = source / "home" / ".config" / "tldw_cli" / "config.toml"
        with config.open("a") as stream:
            stream.write('[logging]\nlog_filename="custom-app.log"\n')
        paths = [
            root / name
            for name in ("custom-app.log", "custom-app.log.1", "custom-app.log.12")
        ]
        for path in paths:
            path.write_bytes(b"retained diagnostic bytes")
        excluded_owner = "diagnostics.logs"
    before = {path: path.read_bytes() for path in paths}
    result = _layout().produce_detached_archive(
        source.absolute(), (tmp_path / "work").absolute(), Event()
    )
    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert not any(row["owner_id"] == excluded_owner for row in manifest["files"])
    assert all(path.read_bytes() == data for path, data in before.items())


@pytest.mark.parametrize("body", [b"", b"not a lock"])
def test_audio_history_lock_is_excluded_only_while_empty(tmp_path, body):
    """TASK-45610: the empty lock audio history edits hold is not durable content."""
    source, root, _old = _base_profile(tmp_path)
    lock = root / "tldw_chatbook_audio_history.json.lock"
    lock.write_bytes(body)
    if body:
        with pytest.raises(ValueError, match="detached_selector_lock_invalid"):
            _layout().produce_detached_archive(
                source.absolute(), (tmp_path / "work").absolute(), Event()
            )
        assert lock.read_bytes() == body
        return
    result = _layout().produce_detached_archive(
        source.absolute(), (tmp_path / "work").absolute(), Event()
    )
    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert not any(
            row["relative_path"].endswith(lock.name) for row in manifest["files"]
        )
    assert lock.read_bytes() == b""


def test_raw_cli_run_logs_import_as_agent_history(tmp_path):
    """TASK-44900: a detached profile holding Raw CLI run logs is importable.

    Before the directory was declared, its files were unknown durable content
    and the whole import refused.
    """
    from tldw_chatbook.Backup_Recovery.profile_paths import (
        LOCAL_COMMAND_RUN_LOG_CONTAINER,
    )

    source, root, _old = _base_profile(tmp_path)
    container = root / LOCAL_COMMAND_RUN_LOG_CONTAINER
    run = container / "local-run-1"
    run.mkdir(parents=True)
    (container / ".gitignore").write_text("*\n")
    (run / "logs.0001.txt").write_bytes(b"retained local command record")
    before = {path: path.read_bytes() for path in container.rglob("*") if path.is_file()}

    result = _layout().produce_detached_archive(
        source.absolute(), (tmp_path / "work").absolute(), Event()
    )

    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        payloads = {
            archive.read(row["payload"])
            for row in manifest["files"]
            if row["owner_id"] == "agents.history"
        }
    assert payloads == {b"*\n", b"retained local command record"}
    assert all(path.read_bytes() == data for path, data in before.items())


def test_raw_cli_run_log_lookalike_is_still_unknown_durable_content(tmp_path):
    source, root, _old = _base_profile(tmp_path)
    (root / ".other-runs").mkdir()
    (root / ".other-runs" / "logs.0001.txt").write_bytes(b"unqualified")
    with pytest.raises(ValueError, match="detached_unknown_content"):
        _layout().produce_detached_archive(
            source.absolute(), (tmp_path / "work").absolute(), Event()
        )


def test_configured_log_lookalike_is_still_unknown_durable_content(tmp_path):
    source, root, _old = _base_profile(tmp_path)
    config = source / "home" / ".config" / "tldw_cli" / "config.toml"
    with config.open("a") as stream:
        stream.write('[logging]\nlog_filename="custom-app.log"\n')
    (root / "custom-app.log.backup").write_bytes(b"unqualified")
    with pytest.raises(ValueError, match="detached_unknown_content"):
        _layout().produce_detached_archive(
            source.absolute(), (tmp_path / "work").absolute(), Event()
        )


def test_sqlite_cannot_gain_an_undeclared_raw_file_owner(tmp_path):
    source, _root, old = _base_profile(tmp_path)
    config = source / "home" / ".config" / "tldw_cli" / "config.toml"
    _research(config.parent / "ui_state.toml")
    selector = old / "Data" / "home" / ".config" / "tldw_cli" / "ui_state.toml"
    with config.open("a") as stream:
        stream.write("[database]\nresearch_db_path=" + json.dumps(str(selector)) + "\n")
    with pytest.raises(ValueError, match="detached_alias_unsupported"):
        _layout().produce_detached_archive(
            source.absolute(), (tmp_path / "work").absolute(), Event()
        )


def test_custom_tts_store_keeps_its_installed_shared_reference_cohort(tmp_path):
    source, _root, old = _base_profile(tmp_path)
    from tldw_chatbook.TTS.recovery import recovery_adapters

    owner = next(
        owner for owner in recovery_adapters() if owner.owner_id == "tts.profile_store"
    )
    custom = source / "custom" / "voice.sqlite"
    custom.parent.mkdir()
    _installed_database(owner, custom)
    config = source / "home" / ".config" / "tldw_cli" / "config.toml"
    with config.open("a") as stream:
        stream.write(
            "[database]\ntts_profiles_db_path="
            + json.dumps(str(old / "Data" / "custom" / "voice.sqlite"))
            + "\n"
        )
    result = _layout().produce_detached_archive(
        source.absolute(), (tmp_path / "work").absolute(), Event()
    )
    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        cohorts = {
            row["owner_id"]: row["shared_group"]
            for row in manifest["producer_inventory"]
            if row["status"] == "included"
            and row["owner_id"] in {"tts.profile_store", "tts.references"}
        }
        assert set(cohorts) == {"tts.profile_store", "tts.references"}
        assert cohorts["tts.profile_store"] == cohorts["tts.references"]


@pytest.mark.parametrize("state", ["empty", "populated", "unexpected", "non_directory"])
def test_restored_canonical_cache_created_by_real_getter_is_narrowly_excluded(
    tmp_path, state
):
    import os
    import subprocess
    import sys

    from Packaging.windows.portable.portable import portable_environment, prepare_data

    source, root, _old = _base_profile(tmp_path)
    cache = root / "embedding_config" / "model_cache_dir"
    config = source / "home" / ".config" / "tldw_cli" / "config.toml"
    with config.open("a") as stream:
        stream.write(
            "[paths]\ndata_dir="
            + json.dumps(str(root.parent))
            + "\n[embedding_config]\nmodel_cache_dir="
            + json.dumps(str(cache))
            + "\n"
        )
    (source / "portable-location.json").write_text(
        json.dumps({"version": 1, "root": str(source.parent)})
    )
    env = portable_environment(source.parent, dict(os.environ))
    prepare_data(source.parent, env)
    if os.environ.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    child = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import json; from tldw_chatbook.config import get_model_cache_dir; print(json.dumps(str(get_model_cache_dir())))",
        ],
        cwd=Path(__file__).parents[2],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout.splitlines()[-1]) == str(cache)
    assert cache.is_dir() and not tuple(cache.iterdir())
    if state == "populated":
        (cache / "retained.bin").write_bytes(b"must not disappear")
    elif state == "unexpected":
        (cache.parent / "unexpected.bin").write_bytes(b"must not disappear")
    elif state == "non_directory":
        cache.rmdir()
        cache.write_bytes(b"must not disappear")
    before = {path: path.read_bytes() for path in source.rglob("*") if path.is_file()}
    if state != "empty":
        with pytest.raises(ValueError, match="detached_restored_cache_unsupported"):
            _layout().produce_detached_archive(
                source.absolute(), (tmp_path / "work").absolute(), Event()
            )
    else:
        result = _layout().produce_detached_archive(
            source.absolute(), (tmp_path / "work").absolute(), Event()
        )
        with zipfile.ZipFile(result.archive) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            exclusions = [
                row
                for row in manifest["exclusions"]
                if "restored_embedding_cache" in row["logical_id"]
            ]
            assert len(exclusions) == 2
            assert all(row["reason"] == "intentionally_excluded" for row in exclusions)
    assert all(path.read_bytes() == data for path, data in before.items())


@pytest.mark.parametrize("notes_present", [True, False])
def test_absent_lazy_default_core_stores_are_reported_and_not_manufactured(
    tmp_path, notes_present
):
    present = {"db.chachanotes.primary"} if notes_present else set()
    source, root, _old = _base_profile(tmp_path, core_owners=present)
    if notes_present:
        from tldw_chatbook.Backup_Recovery.profile_paths import DATABASE_PATHS

        config = source / "home" / ".config" / "tldw_cli" / "config.toml"
        with config.open("a") as stream:
            stream.write("[database]\n")
            for owner, setting, _leaf, legacy in DATABASE_PATHS:
                if owner in {
                    "db.chachanotes.primary",
                    "db.media.primary",
                    "db.prompts.primary",
                    "db.library_collections",
                }:
                    stream.write(
                        setting + '="~/.local/share/tldw_cli/' + legacy + '"\n'
                    )
    before = {path: path.read_bytes() for path in source.rglob("*") if path.is_file()}
    result = _layout().produce_detached_archive(
        source.absolute(), (tmp_path / "work").absolute(), Event()
    )
    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        missing = {
            "db.media.primary",
            "db.prompts.primary",
            "db.library_collections",
            "db.library_ingest_jobs",
        }
        if not notes_present:
            missing.add("db.chachanotes.primary")
        inventory = {
            row["owner_id"]: row
            for row in manifest["producer_inventory"]
            if row["logical_id"]
            == "profile:" + manifest["profile_ids"][0] + ":" + row["owner_id"]
        }
        assert all(inventory[owner]["status"] == "unused" for owner in missing)
        assert not any(row["owner_id"] in missing for row in manifest["files"])
        assert all(
            any(owner in line for line in result.review_lines) for owner in missing
        )
        assert manifest["consistency"] == "partial"
    assert not (root / "tldw_chatbook_media_v2.db").exists()
    assert not (root / "tldw_chatbook_prompts.db").exists()
    assert all(path.read_bytes() == raw for path, raw in before.items())


def test_detached_collection_preserves_a_reference_to_a_missing_media_store(
    tmp_path,
):
    source, root, _old = _base_profile(
        tmp_path, core_owners={"db.chachanotes.primary", "db.library_collections"}
    )
    with sqlite3.connect(root / "tldw_chatbook_library_collections.db") as connection:
        connection.execute(
            "INSERT INTO library_collections(collection_id,name,created_at,updated_at) VALUES ('collection','Retained','now','now')"
        )
        connection.execute(
            "INSERT INTO library_collection_items(membership_id,collection_id,source_type,source_id,created_at) VALUES ('member','collection','media','missing','now')"
        )
    result = _layout().produce_detached_archive(source.absolute(), (tmp_path / "work").absolute(), Event())
    with zipfile.ZipFile(result.archive) as archive:
        files = json.loads(archive.read("manifest.json"))["files"]
        assert all(row["owner_id"] != "db.media.primary" for row in files)
        [collection] = [row for row in files if row["owner_id"] == "db.library_collections"]
        recovered = tmp_path / "recovered-collection.db"
        recovered.write_bytes(archive.read(collection["payload"]))
    with sqlite3.connect(recovered) as connection:
        assert connection.execute(
            "SELECT collection_id,source_type,source_id FROM library_collection_items WHERE membership_id='member'"
        ).fetchone() == ("collection", "media", "missing")


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal", ".lock"])
def test_absent_default_store_with_residual_state_is_never_unused(tmp_path, suffix):
    source, root, _old = _base_profile(tmp_path, core_owners={"db.chachanotes.primary"})
    evidence = root / ("tldw_chatbook_media_v2.db" + suffix)
    evidence.write_bytes(b"retained unresolved state")
    with pytest.raises(
        ValueError, match="detached_(sqlite_orphan_sidecar|unknown_content)"
    ):
        _layout().produce_detached_archive(
            source.absolute(), (tmp_path / "work").absolute(), Event()
        )
    assert evidence.read_bytes() == b"retained unresolved state"
    assert not (tmp_path / "work.tldw-backup.zip").exists()


_PORTABLE_PETS = (
    "tamagotchi_pets.json",
    "tamagotchi_pets.backup_20260101_121314.json",
)


def _portable_pets(source, where):
    """Pet files as a current copy (beside the config) or an older copy (the
    installed Windows roaming folder) holds them (TASK-42000)."""
    folder = (
        source / "home" / ".config" / "tldw_cli"
        if where == "profile"
        else source / "home" / "AppData" / "Roaming" / "tldw_chatbook"
    )
    folder.mkdir(parents=True, exist_ok=True)
    files = {
        name: json.dumps({"portable": {"name": "Nebula " + where, "age": index}}).encode()
        for index, name in enumerate(_PORTABLE_PETS)
    }
    if where == "profile":
        files["tamagotchi_pets.seeded"] = b"{}\n"
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return folder, files


@pytest.mark.parametrize(
    "layout", ["profile", "roaming", "both", "roaming-unknown", "profile-dated-only"]
)
def test_portable_pets_import_from_the_profile_or_an_older_roaming_copy(
    tmp_path, layout
):
    """TASK-42000: a portable copy's own pet files are imported; an older
    copy's roaming pet files are imported only when the profile has none, and
    unknown roaming files still refuse. TASK-42114 review: only the
    profile's pet file or its marker means it has pets of its own; a dated
    copy alone does not, so the roaming pets are imported."""
    source, _root, _old = _base_profile(tmp_path)
    captured = {}
    if layout in ("profile", "both"):
        _, captured = _portable_pets(source, "profile")
    if layout == "profile-dated-only":
        folder = source / "home" / ".config" / "tldw_cli"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "tamagotchi_pets.backup_20250101_000000.json").write_text(
            '{"own": {"name": "Dated only"}}'
        )
    if layout != "profile":
        roaming, files = _portable_pets(source, "roaming")
        if layout != "both":
            captured = files
    if layout == "roaming-unknown":
        (roaming / "unknown-durable.json").write_text("{}")
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    try:
        result = _layout().produce_detached_archive(source, tmp_path / "work", Event())
    except ValueError as error:
        result = str(error)
    if layout == "roaming-unknown":
        assert result == "detached_unknown_content"
    else:
        assert not isinstance(result, str), result
        with zipfile.ZipFile(result.archive) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            rows = [
                row
                for row in manifest["files"]
                if row["owner_id"] == "tamagotchi.config"
            ]
            # TASK-42114: the store's dated copies are listed as excluded and
            # carry no payload; a restore never recreates them.
            assert {
                row["relative_path"]: archive.read(row["payload"]) for row in rows
            } == {
                name: data for name, data in captured.items() if ".backup_" not in name
            }
            assert sorted(
                row["status"]
                for row in manifest["producer_inventory"]
                if row["owner_id"] == "tamagotchi.config"
                and row["logical_id"].endswith(".backup_20260101_121314.json")
            ) == ["intentionally_excluded"]
        assert (
            "Old shared pet files were not imported; this profile has its own."
            in result.review_lines
        ) == (layout == "both")
    assert {p: p.read_bytes() for p in source.rglob("*") if p.is_file()} == before


def test_portable_pet_fresh_selection_and_repeat_move(tmp_path):
    """An older portable copy's roaming pets survive relocation and repeat
    moves, now restored beside the relocated profile's config (TASK-42000)."""
    import subprocess
    import sys

    bundle = tmp_path / "first bundle \u00fc"
    bundle.mkdir()
    # Owner discovery retains native custody for its process lifetime. Seed in
    # a child so the later physical move exercises a retired source process.
    seed_code = """
import sys
from pathlib import Path
from Tests.Backup_Recovery.test_detached_layout import _base_profile,_portable_pets
source,_,_=_base_profile(Path(sys.argv[1]))
_portable_pets(source,'roaming')
"""
    seeded = subprocess.run(
        [sys.executable, "-c", seed_code, str(bundle)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert seeded.returncode == 0, seeded.stderr[-5000:]
    source = bundle / "Data"
    pets = source / "home" / "AppData" / "Roaming" / "tldw_chatbook"
    before = {p.name: p.read_bytes() for p in pets.iterdir()}
    source_bytes = {
        p.relative_to(source).as_posix(): p.read_bytes()
        for p in source.rglob("*")
        if p.is_file()
    }
    relocate = r"""
import sys
from pathlib import Path
from tldw_chatbook.Backup_Recovery.portable_relocation import relocate,WORK_NAME
from tldw_chatbook.Backup_Recovery import isolated_restore as executor
data=Path(sys.argv[1])
original=executor._finish_isolated
def crash(*args,**kwargs):raise OSError('pet staged interruption')
executor._finish_isolated=crash
try:relocate(data,lambda *_:True)
except OSError as error:assert str(error)=='pet staged interruption',str(error)
else:raise AssertionError('missing interruption')
finally:executor._finish_isolated=original
selected=relocate(data,lambda *_:True)
requirements=executor.profile_requirements(selected.profile_id,data/WORK_NAME/selected.attempt/'control')
assert 'tamagotchi.config' in requirements['pending_owners']
assert requirements['pending_owners']==requirements['required_owners']
print('RESTORED_PRIVATE_PET',flush=True)
"""
    read = r"""
import json,os,sys
from pathlib import Path
from tldw_chatbook.Backup_Recovery.portable_relocation import verified_selection,WORK_NAME
from tldw_chatbook.Backup_Recovery.isolated_restore import select_profile,launch_profile
import tldw_chatbook.Backup_Recovery.isolated_restore as executor
data=Path(sys.argv[1]);expected=json.loads(sys.argv[2])
selected=verified_selection(data);control=data/WORK_NAME/selected.attempt/'control'
os.environ['APPDATA']=sys.argv[3]
def observe_child(*args,**kwargs):
    assert kwargs['env']['APPDATA']==str(control.parent/'home/AppData/Roaming')
    return 0
executor.subprocess.call=observe_child
assert launch_profile(selected.profile_id,control)==0
os.environ['APPDATA']=sys.argv[3]
select_profile(selected.profile_id,control)
from tldw_chatbook.Widgets.Tamagotchi.tamagotchi_storage import ConfigFileStorage
store=ConfigFileStorage()
parent=store.filepath.parent
# TASK-42000: an older copy's roaming pets restore beside the profile's config.
assert parent.is_relative_to(control.parent/'profiles'),str(store.filepath)
assert {p.name:p.read_bytes().hex() for p in parent.iterdir() if p.name.startswith('tamagotchi_pets') and p.suffix=='.json'}==expected
assert store.load('portable')['name']=='Nebula roaming'
assert not (control.parent/'home'/'AppData'/'Roaming'/'tldw_chatbook').exists()
assert not Path(sys.argv[3]).exists()
print('FRESH_PRIVATE_PET_READ',flush=True)
"""
    # TASK-42114: the roaming dated copy is excluded and not restored.
    expected = json.dumps(
        {name: data.hex() for name, data in before.items() if ".backup_" not in name}
    )
    host_probe = tmp_path / "must never write inherited roaming"
    for iteration in range(2):
        result = subprocess.run(
            [sys.executable, "-c", relocate, str(source)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-5000:] + result.stdout[-1000:]
        assert "RESTORED_PRIVATE_PET" in result.stdout
        result = subprocess.run(
            [sys.executable, "-c", read, str(source), expected, str(host_probe)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-5000:] + result.stdout[-1000:]
        assert "FRESH_PRIVATE_PET_READ" in result.stdout
        assert all(
            (source / relative).read_bytes() == data
            for relative, data in source_bytes.items()
        )
        if iteration == 0:
            moved = tmp_path / "second moved bundle \u96f2"
            bundle.rename(moved)
            assert not bundle.exists()
            source = moved / "Data"


def test_detached_import_refuses_a_plugin_root_by_name(tmp_path):
    """TASK-40132 M1: plugins restore only in place, and the generic tree walk
    would copy runtime.lock and registry sidecars raw; refuse the root by name."""
    source, root, _old = _base_profile(tmp_path)
    plugins = root / "plugins"
    (plugins / "packages" / "inst").mkdir(parents=True)
    (plugins / "packages" / "inst" / "plugin.json").write_text('{"name": "inst"}')
    (plugins / "runtime.lock").write_bytes(b"")
    with pytest.raises(ValueError, match="detached_owner_unavailable:plugins"):
        _layout().produce_detached_archive(
            source.absolute(), (tmp_path / "work").absolute(), Event()
        )


@pytest.mark.parametrize("changed", [False, True])
def test_actor_pack_persona_images_are_validated_in_a_detached_source(
    tmp_path, changed
):
    """TASK-39116 review r13b-rev1: actor_packs/ goes through its owner's
    validated discovery, so a file whose recorded digest changed refuses rather
    than being copied as a plain tree."""
    import hashlib

    source, root, _old = _base_profile(tmp_path)
    data = b"actor pack persona frame"
    runtime = f"actor_packs/{'a' * 64}/persona-runtime"
    asset = root / runtime / "asset-0001.png"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"changed" if changed else data)
    with sqlite3.connect(root / "tldw_chatbook_ChaChaNotes.db") as connection:
        connection.execute(
            "INSERT INTO persona_visual_packs(id,title) VALUES (1,'Imported')"
        )
        connection.execute(
            "INSERT INTO persona_visual_pack_versions(id,pack_id,version_number,renderer_type,manifest_version,manifest_json,manifest_sha256,storage_relpath) VALUES (1,1,1,'frames',1,'{}',?,?)",
            ("0" * 64, f"{runtime}/manifest.json"),
        )
        connection.execute(
            "INSERT INTO persona_visual_assets(pack_id,pack_version_id,asset_key,role,storage_relpath,mime_type,bytes,sha256,width,height) VALUES (1,1,'idle','frame',?,'image/png',?,?,4,5)",
            (f"{runtime}/asset-0001.png", len(data), hashlib.sha256(data).hexdigest()),
        )
    produce = _layout().produce_detached_archive
    if changed:
        with pytest.raises(
            ValueError, match="detached_owner_unavailable:persona.actor_packs"
        ):
            produce(source.absolute(), (tmp_path / "work").absolute(), Event())
        return
    result = produce(source.absolute(), (tmp_path / "work").absolute(), Event())
    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert [
        row["sha256"]
        for row in manifest["files"]
        if row["owner_id"] == "persona.actor_packs"
    ] == [hashlib.sha256(data).hexdigest()]


@pytest.mark.parametrize("present", [True, False])
def test_detached_import_keeps_interview_drafts_on_the_original_device(
    tmp_path, present
):
    """TASK-40138 AC#1: interview drafts are local-only and their key is
    keyring-only, so a detached source holding them imports with the drafts as
    an excluded row and a review line, instead of refusing as unknown content."""
    source, root, _old = _base_profile(tmp_path)
    paths = [
        Path(str(root / "tldw_chatbook_personal_context_interviews.db") + suffix)
        for suffix in ("", "-wal", "-shm", "-journal")
    ]
    if present:
        for path in paths:
            path.write_bytes(b"keyring-bound interview draft ciphertext")
    before = {path: path.read_bytes() for path in paths if path.exists()}
    result = _layout().produce_detached_archive(
        source.absolute(), (tmp_path / "work").absolute(), Event()
    )
    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert not any(
        row["owner_id"] == "personal_context.interview_drafts"
        for row in manifest["files"]
    )
    assert {
        row["status"]
        for row in manifest["producer_inventory"]
        if row["owner_id"] == "personal_context.interview_drafts"
    } == {"intentionally_excluded"}
    line = "Personal Context interview drafts stay on the original device."
    assert (line in result.review_lines) is present
    assert all(path.read_bytes() == data for path, data in before.items())


@pytest.mark.parametrize(
    ("content", "suffix"),
    [
        *(("bytes", suffix) for suffix in ("", "-wal", "-shm", "-journal")),
        ("valid", ""),
    ],
)
def test_detached_import_refuses_the_personal_context_repository_by_name(
    tmp_path, content, suffix
):
    """TASK-40138 AC#2: the repository's key stays in the original device's
    keyring (detached import is credential-excluded), so the installed captured
    owner (TASK-40134) is refused by name, before any owner opens data: for its
    file or any sidecar, and for a real repository that would pass validation."""
    source, root, _old = _base_profile(tmp_path)
    database = root / "tldw_chatbook_personal_context.db"
    if content == "valid":
        from tldw_chatbook.Personal_Context.key_protector import (
            InMemoryProfileKeyProtector,
        )
        from tldw_chatbook.Personal_Context.repository import (
            PersonalContextRepository,
        )
        from tldw_chatbook.Personal_Context.service import PersonalContextService

        PersonalContextService(
            PersonalContextRepository(
                database, key_protector=InMemoryProfileKeyProtector()
            )
        ).create_profile()
    else:
        Path(str(database) + suffix).write_bytes(b"keyring-bound ciphertext rows")
    before = {
        path: path.read_bytes() for path in source.rglob("*") if path.is_file()
    }
    work = (tmp_path / "work").absolute()
    with pytest.raises(
        ValueError, match="^detached_owner_unavailable:personal_context.repository$"
    ):
        _layout().produce_detached_archive(source.absolute(), work, Event())
    assert {
        path: path.read_bytes() for path in source.rglob("*") if path.is_file()
    } == before
    # TASK-40134 AC#11: no archive is produced without the key.
    assert not work.exists() or not any(work.rglob("*.zip"))


@pytest.mark.parametrize(("history", "version"), [("dev", 92), ("checkpoint", 97)])
def test_populated_historical_archive_restores_all_chachanotes_aliases(
    tmp_path, history, version
):
    from contextlib import closing

    from Tests.DB.fixtures.chachanotes_histories import CHAT, NOTE, copy_history
    from tldw_chatbook.Backup_Recovery.archive_reader import acquire
    from tldw_chatbook.Backup_Recovery.destinations import resolve_destinations
    from tldw_chatbook.Backup_Recovery.isolated_restore import restore_isolated
    from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits
    from tldw_chatbook.Backup_Recovery.profile_paths import database_leaf
    from tldw_chatbook.DB.recovery_core_schema import CHACHANOTES_V101_SCHEMAS

    source, root, _ = _base_profile(tmp_path, core_owners=set())
    original = copy_history(
        root / database_leaf("chachanotes_db_path"), history, version
    )
    before = original.read_bytes()
    result = _layout().produce_detached_archive(source, tmp_path / "work", Event())
    with zipfile.ZipFile(result.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    (profile,) = manifest["profile_ids"]
    primary = "db.chachanotes.primary"
    owners = {
        primary,
        "study.local",
        "quiz.local",
        "chat.attachments",
        "notes.sync_bindings",
    }
    payloads = {
        row["owner_id"]: row for row in manifest["files"] if row["owner_id"] in owners
    }
    assert set(payloads) == owners
    assert len({row["sha256"] for row in payloads.values()}) == 1
    sealed = acquire(
        result.archive, tmp_path / "inspection", ArchiveLimits(), None, Event()
    )
    destination = tmp_path / "destinations"
    destination.mkdir(mode=0o700)
    plan = resolve_destinations(
        sealed,
        mode="isolated",
        profile_bases={profile: destination / "restored-profile"},
        external_destinations={},
        target=None,
        profile_names={profile: "Restored"},
    )
    assert restore_isolated(sealed, plan, tmp_path / "control", Event())
    paths = {dict(plan.restore)[row["logical_id"]] for row in payloads.values()}
    (restored,) = paths
    assert restored != original
    with closing(sqlite3.connect(restored)) as db:
        assert db.execute("SELECT version FROM db_schema_version").fetchone() == (101,)
        assert (
            tuple(
                row[0]
                for row in db.execute(
                    "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY type,name"
                )
            )
            in CHACHANOTES_V101_SCHEMAS
        )
        assert db.execute(
            "SELECT content FROM notes WHERE id=?", (NOTE,)
        ).fetchone() == ("fixture body",)
        assert db.execute(
            "SELECT title FROM conversations WHERE id=?", (CHAT,)
        ).fetchone() == ("fixture chat",)
        assert db.execute(
            "SELECT COUNT(*) FROM note_sync_replica_receipts WHERE object_id=?", (NOTE,)
        ).fetchone() == (int(history == "checkpoint"),)
        assert db.execute(
            "SELECT revision FROM console_tool_override_preferences WHERE conversation_id=?",
            (CHAT,),
        ).fetchone() == ((4,) if history == "dev" else None)
    assert original.read_bytes() == before


@pytest.mark.parametrize("content", [b"", b"keep these bytes"])
@pytest.mark.parametrize("owner,key,suffix", [
    ("db.library_collections", "library_collections_db_path", "reading-sync.lock"),
    ("db.prompts.primary", "prompts_db_path", "prompt-sync.lock"),
    ("db.workspaces", "workspaces_db_path", "workspace-sync.lock"),
])
def test_detached_library_sync_lock_is_excluded_only_when_empty(tmp_path, content, owner, key, suffix):
    from tldw_chatbook.Backup_Recovery.profile_paths import database_leaf

    source, root, _ = _base_profile(tmp_path, core_owners={owner})
    name = database_leaf(key)
    if owner == "db.workspaces":
        from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

        WorkspaceDB(root / name, "workspace-inventory").close()
    lock = root / (name + "." + suffix)
    lock.write_bytes(content)
    if content:
        with pytest.raises(ValueError, match="detached_selector_lock_invalid"):
            _layout().produce_detached_archive(source, tmp_path / "work", Event())
    else:
        result = _layout().produce_detached_archive(source, tmp_path / "work", Event())
        with zipfile.ZipFile(result.archive) as archive:
            manifest = json.loads(archive.read("manifest.json"))
        assert any(
            row["owner_id"] == owner for row in manifest["files"]
        )
        assert all(row["relative_path"] != lock.name for row in manifest["files"])
        assert any(
            row["logical_id"].endswith(":" + suffix)
            for row in manifest["exclusions"]
        )
    assert lock.read_bytes() == content


@pytest.mark.parametrize("member", ["a" * 64, "my-file"])
def test_detached_media_download_cache_preserves_local_prefix_and_refuses_unknown_data(
    tmp_path, member
):
    from tldw_chatbook.Backup_Recovery.profile_paths import database_leaf

    source, root, _ = _base_profile(tmp_path, core_owners={"db.media.primary"})
    cache = root / (database_leaf("media_db_path") + ".original-downloads")
    cache.mkdir(mode=0o700)
    prefix = cache / member
    prefix.write_bytes(b"resumable prefix")
    if member == "my-file":
        with pytest.raises(ValueError, match="detached_media_download_cache_invalid"):
            _layout().produce_detached_archive(source, tmp_path / "work", Event())
    else:
        result = _layout().produce_detached_archive(source, tmp_path / "work", Event())
        with zipfile.ZipFile(result.archive) as archive:
            manifest = json.loads(archive.read("manifest.json"))
        assert any(row["owner_id"] == "db.media.primary" for row in manifest["files"])
        assert not any(row["relative_path"] == member for row in manifest["files"])
        assert any(
            row["logical_id"].endswith(":original-downloads:" + member)
            for row in manifest["exclusions"]
        )
    assert prefix.read_bytes() == b"resumable prefix"
