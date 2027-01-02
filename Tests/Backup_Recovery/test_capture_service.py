"""Public backup uses the reviewed policy and an actual native capture session."""

from threading import Event

import pytest

from Tests.Backup_Recovery.test_operational_owners import STORES
from tldw_chatbook.Backup_Recovery import bootstrap, owner_registry
from tldw_chatbook.Backup_Recovery.capture_service import capture, preview_capture


def _populate_required_dependencies(preview):
    """Build actual source stores needed by the installed dependency declarations."""
    import sqlite3
    from contextlib import closing
    from importlib import import_module

    from tldw_chatbook.Chat.console_semantic_revision import (
        install_semantic_coordination,
    )
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.DB.Prompts_DB import PromptsDatabase
    from tldw_chatbook.TTS.profile_schema import open_profile_store

    # Callers include fresh child processes, each its own composition root;
    # the chat rows seeded below need the fail-closed port (idempotent).
    install_semantic_coordination()

    # An owner may also declare sidecars (the TTS lease lock, for example).
    # Populate its primary logical record instead of the last path encountered.
    paths = {
        item.owner: item.path
        for item in preview.items
        if item.path is not None and item.logical_id.endswith(":" + item.owner)
    }
    for owner, cls in (
        ("db.chachanotes.primary", CharactersRAGDB),
        ("db.media.primary", MediaDatabase),
        ("db.prompts.primary", PromptsDatabase),
    ):
        path = paths[owner]
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        store = cls(path, "backup-fixture")
        if owner == "db.chachanotes.primary":
            character = store.add_character_card({"name": "Backup fixture"})
            conversation = store.add_conversation(
                {"title": "Retained media", "character_id": character}
            )
            message = store.add_message(
                {
                    "conversation_id": conversation,
                    "sender": "user",
                    "content": "Retained media",
                }
            )
        store.close()
    for name in ("workspaces", "agent_runs", "file_notes"):
        module, symbol, _, owner, _ = STORES[name]
        # In the app, loading config creates this folder. The mkdir above covers
        # it only when these stores share a folder with those (TASK-59483).
        paths[owner].parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        cls = getattr(import_module("tldw_chatbook." + module), symbol)
        if name == "file_notes":
            # Initialize the actual installed SQLite schema without invoking
            # unrelated process-global directory/config fixture enrollment.
            store = cls(":memory:")
            with closing(sqlite3.connect(paths[owner])) as destination:
                store._get_connection().backup(destination)
        elif name == "agent_runs":
            from Tests.agent_runs_owner import owned_agent_runs_db

            store = owned_agent_runs_db(paths[owner])
        else:
            store = cls(paths[owner])
        store.close()
    paths["tts.profile_store"].parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with closing(open_profile_store(paths["tts.profile_store"])):
        pass
    paths["skills"].parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    paths["skills"].mkdir(mode=0o700)
    return message


@pytest.mark.parametrize(
    ("damage_payload", "include_external"),
    [(False, False), (True, False), (False, True)],
)
def test_public_config_capture_and_publication_without_profile_rebinding(
    tmp_path, monkeypatch, damage_payload, include_external
):
    import json

    from tldw_chatbook.Backup_Recovery.archive_writer import write_archive

    source = tmp_path / "source" / "config.toml"
    source.parent.mkdir(mode=0o700)
    source.write_text(
        f'[general]\nusers_name="fixture"\n[paths]\ndata_dir="{tmp_path / "data"}"\n[api_settings.openai]\napi_key="synthetic-secret"\n'
    )
    source.chmod(0o600)
    root = tmp_path / "bootstrap"
    monkeypatch.setattr(bootstrap, "default_bootstrap_root", lambda: root)
    monkeypatch.setattr(owner_registry, "_adapters", {})
    options = {"allow_partial": True, "staging_parent": tmp_path}
    if include_external:
        external = tmp_path / "external"
        external.mkdir()
        (external / "empty").mkdir()
        (external / "document.txt").write_text("explicitly selected external content")
        options["external_roots"] = (external,)
    preview = preview_capture((source,), options=options)
    message = _populate_required_dependencies(preview)
    audio_history = next(
        item.path for item in preview.items if item.owner == "audio.history"
    )
    audio_history.write_text(
        '{"items":[{"id":1,"text":"retained speech","content_base64":"YXVkaW8="}]}'
    )
    audio_history.chmod(0o600)
    from tldw_chatbook.Backup_Recovery.recovered_media import RecoveredMedia

    media = tmp_path / "source-media.bin"
    media.write_bytes(b"saved opaque media bytes")
    recovered_root = next(
        item.path for item in preview.items if item.owner == "recovered.media"
    )
    profile = next(
        item.logical_id.split(":")[1]
        for item in preview.items
        if item.owner == "config"
    )
    store = RecoveredMedia(recovered_root)
    asset_id = store.retain(
        media, profile=profile, message=message, slug="saved", media_type="image/png"
    )
    preview = preview_capture((source,), options=options)
    assert not any(
        item.owner == "audio.history"
        and item.logical_id.endswith(":participant_pending")
        for item in preview.items
    )
    assert not set(preview.issues) - {
        "unsupported",
        "unavailable",
        "missing_required",
        "unsupported_owner",
    }, preview.issues
    destination = tmp_path / "saved.tldw-backup.zip"
    original_bytes = {
        item.path: item.path.read_bytes()
        for item in preview.items
        if item.status == "included" and item.path is not None
    }
    if damage_payload:
        from tldw_chatbook.Backup_Recovery.capture import CaptureReviewRequired
        from tldw_chatbook.Backup_Recovery.recovered_media import _RecoveredAdapter

        original_capture = _RecoveredAdapter.capture

        def corrupt_staged_payload(self, item, destination, cancel):
            original_capture(self, item, destination, cancel)
            if item.path.name.endswith(".payload"):
                destination.write_bytes(b"damaged staged copy")

        monkeypatch.setattr(_RecoveredAdapter, "capture", corrupt_staged_payload)
        with pytest.raises(CaptureReviewRequired) as error:
            capture(
                (source,),
                preview.scope_digest,
                destination,
                options=options,
                cancel=Event(),
            )
        assert error.value.issues == ("recovered_payload_missing",)
        assert not destination.exists()
        assert not list(tmp_path.glob("capture-*"))
        assert all(
            path.read_bytes() == content for path, content in original_bytes.items()
        )
        return
    result = capture(
        (source,), preview.scope_digest, destination, options=options, cancel=Event()
    )
    assert bootstrap._records(root) == ([], [])
    manifest = json.loads(result.manifest_bytes)
    producers = {item["logical_id"]: item for item in manifest["producer_inventory"]}
    assert set(producers) == {
        item["logical_id"]
        for item in (
            *manifest["files"],
            *manifest["directories"],
            *manifest["exclusions"],
        )
    }
    for file in manifest["files"]:
        assert producers[file["logical_id"]]["owner_id"] == file["owner_id"]
        assert file["metadata"]["version"] == 1
    audio_payload = next(
        file for file in manifest["files"] if file["owner_id"] == "audio.history"
    )
    assert (
        result.root / audio_payload["payload"]
    ).read_bytes() == audio_history.read_bytes()
    assert manifest["consistency"] == "partial"
    payload = next(
        file
        for file in manifest["files"]
        if file["relative_path"] == asset_id + ".payload"
    )
    assert (result.root / payload["payload"]).read_bytes() == media.read_bytes()
    if include_external:
        external_payload = next(
            file for file in manifest["files"] if file["owner_id"] == "external.files"
        )
        assert (result.root / external_payload["payload"]).read_bytes() == (
            external / "document.txt"
        ).read_bytes()
        assert any(
            item.owner == "external.files"
            and item.path == external / "empty"
            and item.status == "included_directory"
            for item in result.inventory.items
        )
    assert not result.inventory.complete
    assert all(
        b"synthetic-secret" not in (result.root / file["payload"]).read_bytes()
        for file in manifest["files"]
    )
    sealed = write_archive(result, destination, password=None, cancel=Event())
    assert sealed.path == destination
    assert destination.is_file()
    assert "synthetic-secret" in source.read_text()
    assert all(path.read_bytes() == content for path, content in original_bytes.items())


def test_budget_change_requires_preview_before_control_creation(tmp_path, monkeypatch):
    source = tmp_path / "config.toml"
    source.write_text(
        f'[general]\nusers_name="fixture"\n[paths]\ndata_dir="{tmp_path / "data"}"\n'
    )
    root = tmp_path / "bootstrap"
    monkeypatch.setattr(bootstrap, "default_bootstrap_root", lambda: root)
    monkeypatch.setattr(owner_registry, "_adapters", {})
    options = {"allow_partial": True, "byte_budget": 1024**2}
    preview = preview_capture((source,), options=options)
    with pytest.raises(ValueError, match="capture_review_required"):
        capture(
            (source,),
            preview.scope_digest,
            tmp_path / "saved.tldw-backup.zip",
            options={**options, "byte_budget": 1024**3},
            cancel=Event(),
        )
    assert not root.exists()


def test_unenrolled_default_profile_backs_up_through_the_known_profiles_selection(
    tmp_path, monkeypatch
):
    """Pin for TASK-34100.16.1: a fresh profile's own config stays in capture scope.

    Backup & Restore asks for "all known local profiles" plus the running
    config. Builds from 2026-10-05 refused that capture on a fresh, unenrolled
    profile with ``capture_source_outside_scope``: the selected config path was
    outside the maintenance session's roots. It no longer reproduces live
    (4de437a5c5, and again on the dev 26b2e677dd rebase: g161v5-a/05). This is
    a non-reproduction pin, not a RED test: it passes on that base, and fails
    when a mutation drops the config from the capture roots. It keeps the UI's
    selection shape, the default config location under a scratch HOME and real
    stores, through a verified archive. Should the refusal return, it now
    reaches the user as its own actionable code (``test_group_issues``).
    """
    import json

    from tldw_chatbook.Backup_Recovery import capture_service
    from tldw_chatbook.Backup_Recovery.archive_reader import acquire
    from tldw_chatbook.Backup_Recovery.archive_writer import write_archive
    from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits

    home = tmp_path / "home"
    source = home / ".config" / "tldw_cli" / "config.toml"
    source.parent.mkdir(parents=True, mode=0o700)
    data = home / ".local" / "share" / "tldw_cli"
    source.write_text(
        f'[general]\nusers_name="default_user"\n[paths]\ndata_dir="{data}"\n'
    )
    source.chmod(0o600)
    root = source.parent / "recovery-bootstrap"
    monkeypatch.setattr(bootstrap, "default_bootstrap_root", lambda: root)
    monkeypatch.setattr(owner_registry, "_adapters", {})
    # The running profile is the default one: both locators name this file.
    monkeypatch.setattr(capture_service, "effective_config_path", lambda: source)
    monkeypatch.setattr(capture_service, "default_config_path", lambda: source)
    options = {"allow_partial": True, "staging_parent": tmp_path}
    preview = preview_capture((source,), options=options, include_known_profiles=True)
    _populate_required_dependencies(preview)
    preview = preview_capture((source,), options=options, include_known_profiles=True)
    destination = tmp_path / "fresh.tldw-backup.zip"

    result = capture(
        (source,),
        preview.scope_digest,
        destination,
        options=options,
        cancel=Event(),
        include_known_profiles=True,
    )

    assert bootstrap._records(root) == ([], []), "capture must not enroll the profile"
    manifest = json.loads(result.manifest_bytes)
    owners = {file["owner_id"] for file in manifest["files"]}
    assert {"config", "db.chachanotes.primary"} <= owners
    sealed = write_archive(result, destination, password=None, cancel=Event())
    verified = acquire(
        sealed.path, tmp_path / "inspect", ArchiveLimits(), None, Event()
    )
    assert verified.digest == sealed.digest


def test_device_state_store_lifecycle_does_not_void_a_reviewed_scope(
    tmp_path, monkeypatch
):
    """The excluded Notes device-state store may open and close between steps.

    TASK-34100.16.1: Library opens ``tldw_chatbook_notes_sync_state.db`` in WAL
    mode. A Review taken while it was open recorded its ``-wal``/``-shm`` files
    with file metadata; a backup's pause then closed the store, SQLite removed
    both, and Create rediscovered them without metadata. The reviewed digest no
    longer matched and the backup ended in ``scope_changed`` (live inventory
    diff: only those two items' metadata). The store is device-local and never
    captured, so its files coming and going is not a change of backup scope.
    """
    from pathlib import Path

    from tldw_chatbook.Backup_Recovery import capture_service
    from tldw_chatbook.Notes.notes_device_state_store import NotesDeviceStateStore

    home = tmp_path / "home"
    source = home / ".config" / "tldw_cli" / "config.toml"
    source.parent.mkdir(parents=True, mode=0o700)
    data = home / ".local" / "share" / "tldw_cli"
    source.write_text(
        f'[general]\nusers_name="default_user"\n[paths]\ndata_dir="{data}"\n'
    )
    source.chmod(0o600)
    root = source.parent / "recovery-bootstrap"
    monkeypatch.setattr(bootstrap, "default_bootstrap_root", lambda: root)
    monkeypatch.setattr(owner_registry, "_adapters", {})
    monkeypatch.setattr(capture_service, "effective_config_path", lambda: source)
    monkeypatch.setattr(capture_service, "default_config_path", lambda: source)
    options = {"allow_partial": True, "staging_parent": tmp_path}

    def review():
        return preview_capture((source,), options=options, include_known_profiles=True)

    first = review()
    database = next(
        item.path
        for item in first.items
        if item.owner == "notes.sync_state"
        and item.logical_id.endswith(":notes.sync_state")
    )
    sidecars = [Path(f"{database}{suffix}") for suffix in ("-wal", "-shm")]
    # A started profile whose Library has not opened the device-state store yet.
    _populate_required_dependencies(first)
    assert not database.exists()
    before = review().scope_digest
    store = NotesDeviceStateStore(database)
    try:
        store.initialize()
        with store.transaction() as connection:  # a held WAL read, as Library's
            connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
        assert database.exists() and all(path.exists() for path in sidecars)
        while_open = review().scope_digest
    finally:
        store.close()
    assert not any(path.exists() for path in sidecars), "SQLite kept its sidecars"
    after_close = review().scope_digest

    assert after_close == while_open, "closing the store voided the review"
    assert before == while_open, "opening the store voided the review"


@pytest.mark.parametrize(
    "owner",
    ["notes.sync_state", "personal_context.interview_drafts"],
)
def test_local_sqlite_wal_lifecycle_does_not_void_a_reviewed_scope(
    tmp_path, monkeypatch, owner
):
    """No uncaptured local SQLite store's WAL open/close changes the scope.

    TASK-34100.16.1 review: the excluded stores (the Notes device state and
    the Personal Context interview drafts) share the fixed code path; Create
    runs with the digest reviewed while the store was open.
    ``personal_context.repository`` was a third case, a strict xfail for
    TASK-34100.16.1.1, until dev's TASK-40134 captured that database through
    its own owner (one row, no sidecar rows). This test's foreign-schema file
    is refused there as unsupported, so the case no longer measured the WAL
    lifecycle and was dropped at the 2026-11-19 rebase.
    """
    import sqlite3
    from contextlib import closing
    from pathlib import Path

    from tldw_chatbook.Backup_Recovery import capture_service

    home = tmp_path / "home"
    source = home / ".config" / "tldw_cli" / "config.toml"
    source.parent.mkdir(parents=True, mode=0o700)
    data = home / ".local" / "share" / "tldw_cli"
    source.write_text(
        f'[general]\nusers_name="default_user"\n[paths]\ndata_dir="{data}"\n'
    )
    source.chmod(0o600)
    root = source.parent / "recovery-bootstrap"
    monkeypatch.setattr(bootstrap, "default_bootstrap_root", lambda: root)
    monkeypatch.setattr(owner_registry, "_adapters", {})
    monkeypatch.setattr(capture_service, "effective_config_path", lambda: source)
    monkeypatch.setattr(capture_service, "default_config_path", lambda: source)
    options = {"allow_partial": True, "staging_parent": tmp_path}

    def review():
        return preview_capture((source,), options=options, include_known_profiles=True)

    first = review()
    database = next(
        item.path
        for item in first.items
        if item.owner == owner and item.logical_id.endswith(":" + owner)
    )
    sidecars = [Path(f"{database}{suffix}") for suffix in ("-wal", "-shm")]
    _populate_required_dependencies(first)
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as connection:  # a store in use before
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE IF NOT EXISTS t (x)")
        connection.commit()
    assert not any(path.exists() for path in sidecars)
    before = review().scope_digest
    held = sqlite3.connect(database)
    try:
        held.execute("BEGIN")
        held.execute("SELECT count(*) FROM t").fetchone()  # a held WAL read
        assert all(path.exists() for path in sidecars)
        while_open = review().scope_digest
    finally:
        held.close()
    assert not any(path.exists() for path in sidecars), "SQLite kept its sidecars"
    after_close = review().scope_digest

    assert after_close == while_open, "closing the store voided the review"
    assert before == while_open, "opening the store voided the review"
    result = capture(
        (source,),
        while_open,
        tmp_path / "after-close.tldw-backup.zip",
        options=options,
        cancel=Event(),
        include_known_profiles=True,
    )
    assert result.manifest_bytes


def test_one_backup_parses_each_replace_record_once(
    tmp_path, monkeypatch, helper_resource_root
):
    """Each discovery pass opens seven new ``Journal`` objects for a completed
    Replace. Every one parsed its whole log: 7 times in the review and 28 times
    while the backup was made."""
    from collections import Counter
    from dataclasses import replace

    from Tests.Backup_Recovery.test_held_sqlite_rollback import replacement_case
    from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
    from tldw_chatbook.Backup_Recovery import credentials, crypto, journal, replacement
    from tldw_chatbook.runtime_policy.server_credentials import (
        KeyringServerCredentialStore,
    )

    store = KeyringServerCredentialStore(keyring_backend=FakeKeyring())
    monkeypatch.setattr(credentials, "_credential_store", lambda: store)
    monkeypatch.setattr(crypto, "_package_resource_root", lambda: helper_resource_root)

    def data_folder(live):
        (live / "data").mkdir(mode=0o700)
        (live / "data" / "Local").mkdir(mode=0o700)
        return ()

    parsed, real_validate = Counter(), journal._validate

    def validate(event, evidence, prior, **kwargs):
        parsed[len(prior)] += 1
        return real_validate(event, evidence, prior, **kwargs)

    with replacement_case(
        tmp_path, monkeypatch, prepared=False, extras=data_folder
    ) as (candidate, plan, _, _, _, selector):
        operation = replacement.replace(
            replace(
                plan, acknowledged_credential_issues=("credential_format_unreadable",)
            ),
            candidate,
            control_root=tmp_path / "control",
            rollback_password=b"original",
            cancel=Event(),
        )
        log = journal.Journal(tmp_path / "control", operation).root
        once = dict.fromkeys(range(len(list(log.glob("0*.json")))), 1)
        assert len(once) > 20
        options = {"allow_partial": True, "staging_parent": tmp_path}
        _populate_required_dependencies(preview_capture((selector,), options=options))
        monkeypatch.setattr(journal, "_validate", validate)
        preview = preview_capture((selector,), options=options)
        reviewed = dict(parsed)
        parsed.clear()
        capture(
            (selector,),
            preview.scope_digest,
            tmp_path / "again.tldw-backup.zip",
            options=options,
            cancel=Event(),
        )
        assert (reviewed, dict(parsed)) == (once, once)


def _reviewable_default_profile(tmp_path, monkeypatch):
    """Return the config, options and data folder of a populated default profile."""
    from tldw_chatbook.Backup_Recovery import capture_service

    home = tmp_path / "home"
    source = home / ".config" / "tldw_cli" / "config.toml"
    source.parent.mkdir(parents=True, mode=0o700)
    data = home / ".local" / "share" / "tldw_cli"
    source.write_text(
        f'[general]\nusers_name="default_user"\n[paths]\ndata_dir="{data}"\n'
    )
    source.chmod(0o600)
    root = source.parent / "recovery-bootstrap"
    monkeypatch.setattr(bootstrap, "default_bootstrap_root", lambda: root)
    monkeypatch.setattr(owner_registry, "_adapters", {})
    monkeypatch.setattr(capture_service, "effective_config_path", lambda: source)
    monkeypatch.setattr(capture_service, "default_config_path", lambda: source)
    options = {"allow_partial": True, "staging_parent": tmp_path}
    _populate_required_dependencies(preview_capture((source,), options=options))
    return source, options, data / "default_user"


def _interrupted_heartbeat_write(heartbeat):
    """Leave the real temporary file of a heartbeat write that never finished."""
    from datetime import datetime, timezone

    from tldw_chatbook.Scheduling import scheduler_heartbeat
    from tldw_chatbook.Utils import atomic_file_ops

    before = set(heartbeat.parent.iterdir())
    with pytest.MonkeyPatch.context() as patch:

        def interrupted(*_args):
            raise KeyboardInterrupt

        patch.setattr(atomic_file_ops.os, "replace", interrupted)
        with pytest.raises(KeyboardInterrupt):
            scheduler_heartbeat.write_heartbeat(
                heartbeat,
                scheduler_heartbeat.SchedulerHeartbeat(datetime.now(timezone.utc)),
            )
    (temporary,) = set(heartbeat.parent.iterdir()) - before
    return temporary


@pytest.mark.parametrize("heartbeat_exists", [True, False])
def test_heartbeat_write_does_not_void_a_reviewed_scope(
    tmp_path, monkeypatch, heartbeat_exists
):
    """TASK-49280: a heartbeat save between Review and Create is not a new file.

    The scheduler saves its heartbeat every 30 s through a temporary file in
    the data folder. Discovery listed that file as unknown, so Create ended in
    ``scope_changed``. A file left by a crash must not void a review either.
    """
    source, options, data = _reviewable_default_profile(tmp_path, monkeypatch)
    heartbeat = data / "scheduler_heartbeat.json"
    if heartbeat_exists:
        heartbeat.write_text("{}")
    reviewed = preview_capture((source,), options=options)

    temporary = _interrupted_heartbeat_write(heartbeat)

    result = capture(
        (source,),
        reviewed.scope_digest,
        tmp_path / "during-heartbeat.tldw-backup.zip",
        options=options,
        cancel=Event(),
    )
    assert temporary.name.encode() not in result.manifest_bytes
    during = preview_capture((source,), options=options)
    assert temporary.exists()
    assert not any(item.path == temporary for item in during.items)


def test_unrelated_unknown_file_still_voids_a_reviewed_scope(tmp_path, monkeypatch):
    """TASK-49280: only the temporary file of a declared file is skipped."""
    source, options, data = _reviewable_default_profile(tmp_path, monkeypatch)
    reviewed = preview_capture((source,), options=options)
    unknown = data / ".my_notes.json.abcd1234.tmp"
    unknown.write_text("no declared file has this name")

    during = preview_capture((source,), options=options)
    assert [item.owner for item in during.items if item.path == unknown] == ["unknown"]
    with pytest.raises(ValueError, match="capture_review_required") as refused:
        capture(
            (source,),
            reviewed.scope_digest,
            tmp_path / "refused.tldw-backup.zip",
            options=options,
            cancel=Event(),
        )
    assert refused.value.issues == ("scope_changed",)


def test_console_tokenizer_lookup_leaves_no_tokenizers_root_to_restore(
    tmp_path, monkeypatch
):
    """A profile that only used Console carries no custom-tokenizers root.

    TASK-34100.16.1 review (AC#3): opening Console constructed the tokenizer
    manager, which created an empty ``~/.config/tldw_cli/tokenizers`` (0755).
    Every later archive then carried ``tokenizers.custom`` as an included
    root, and isolated restore on a new machine (where that shared folder does
    not exist as an empty owner-only container) refused every folder with
    ``isolated_destination_parent_overlaps_control``. Only a write creates
    the folder now, owner-only.
    """
    from tldw_chatbook.Backup_Recovery import capture_service
    from tldw_chatbook.Utils.custom_tokenizers import CustomTokenizerManager

    home = tmp_path / "home"
    source = home / ".config" / "tldw_cli" / "config.toml"
    source.parent.mkdir(parents=True, mode=0o700)
    data = home / ".local" / "share" / "tldw_cli"
    source.write_text(
        f'[general]\nusers_name="default_user"\n[paths]\ndata_dir="{data}"\n'
    )
    source.chmod(0o600)
    monkeypatch.setenv("HOME", str(home))
    root = source.parent / "recovery-bootstrap"
    monkeypatch.setattr(bootstrap, "default_bootstrap_root", lambda: root)
    monkeypatch.setattr(owner_registry, "_adapters", {})
    monkeypatch.setattr(capture_service, "effective_config_path", lambda: source)
    monkeypatch.setattr(capture_service, "default_config_path", lambda: source)
    options = {"allow_partial": True, "staging_parent": tmp_path}
    tokenizers = source.parent / "tokenizers"

    manager = CustomTokenizerManager()  # what Console's token display builds
    assert manager.get_tokenizer_for_model("gpt-4o", "openai") is None
    assert manager.list_available_tokenizers() == []
    preview = preview_capture((source,), options=options, include_known_profiles=True)

    assert not tokenizers.exists(), "a read created the tokenizers folder"
    assert {
        item.status for item in preview.items if item.owner == "tokenizers.custom"
    } == {"unused"}
    manager.add_mapping("model", "tokenizer")  # the first write creates it
    assert tokenizers.is_dir() and tokenizers.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("legacy_folder", [False, True], ids=["console_read", "legacy_folder"])
def test_console_opened_profile_archive_passes_isolated_review_on_a_fresh_home(
    tmp_path, monkeypatch, legacy_folder
):
    """AC#3's real failure, automated: isolated Review restore on a new machine.

    TASK-34100.16.1 review v5r2 (R2-5). Live, every archive from a profile that
    had opened Console carried ``tokenizers.custom``, and Review restore of it
    as an isolated profile on a fresh HOME refused every folder with
    ``isolated_destination_parent_overlaps_control`` (g161v5-rt/05-07). The
    ``legacy_folder`` case was this check's negative control: an archive made
    while the empty 0755 folder earlier builds created exists carries an empty
    ``tokenizers.custom`` root, and was refused the same way. TASK-34100.16.1.2
    AC#2 flipped it: an empty tokenizers root has nothing to restore, so it is
    not published, and that archive restores on a fresh HOME without creating
    the shared folder.
    """
    from tldw_chatbook.Backup_Recovery import archive_reader, capture_service
    from tldw_chatbook.Backup_Recovery.archive_writer import write_archive
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.Utils.custom_tokenizers import CustomTokenizerManager

    home = tmp_path / "old"
    source = home / ".config" / "tldw_cli" / "config.toml"
    source.parent.mkdir(parents=True, mode=0o700)
    data = home / ".local" / "share" / "tldw_cli"
    source.write_text(
        f'[general]\nusers_name="default_user"\n[paths]\ndata_dir="{data}"\n'
    )
    source.chmod(0o600)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(
        bootstrap, "default_bootstrap_root", lambda: source.parent / "recovery-bootstrap"
    )
    monkeypatch.setattr(owner_registry, "_adapters", {})
    monkeypatch.setattr(capture_service, "effective_config_path", lambda: source)
    monkeypatch.setattr(capture_service, "default_config_path", lambda: source)
    options = {"allow_partial": True, "staging_parent": tmp_path}
    if legacy_folder:
        (source.parent / "tokenizers").mkdir(mode=0o755)
    CustomTokenizerManager().get_tokenizer_for_model("gpt-4o", "openai")  # Console
    preview = preview_capture((source,), options=options, include_known_profiles=True)
    _populate_required_dependencies(preview)
    preview = preview_capture((source,), options=options, include_known_profiles=True)
    archive = tmp_path / "console.tldw-backup.zip"
    captured = capture(
        (source,),
        preview.scope_digest,
        archive,
        options=options,
        cancel=Event(),
        include_known_profiles=True,
    )
    sealed = write_archive(captured, archive, password=None, cancel=Event())

    # The new machine: a fresh HOME where setup has made only its config folder.
    config = tmp_path / "new" / ".config" / "tldw_cli"
    config.mkdir(parents=True, mode=0o700)
    monkeypatch.setenv("HOME", str(tmp_path / "new"))
    monkeypatch.setattr(
        bootstrap, "default_bootstrap_root", lambda: config / "recovery-bootstrap"
    )
    restores = tmp_path / "new" / "restores"
    restores.mkdir(mode=0o700)
    service = RecoveryService(config / "recovery" / "control")
    try:
        inspection = service.start_inspection(sealed.path, password=None)
        assert service.wait(inspection, timeout=120)["state"] == "succeeded"
        slots = [
            slot["logical_id"]
            for slot in service.summary(inspection)["destination_slots"]
            if slot["kind"] == "profile_base"
        ]
        assert len(slots) == 1

        def review():
            return service.preview_restore(
                inspection,
                mode="isolated",
                profile_bases={slots[0]: restores / "g161"},
                external_destinations={},
                target=None,
                profile_names={slots[0]: "Restored"},
            )

        plan = review()
        assert plan.mode == "isolated"
        shared = config / "tokenizers"
        assert all(
            path != shared and shared not in path.parents
            for _, path in (*plan.destinations, *plan.restore)
        )
        if legacy_folder:
            # The empty legacy root is in the archive, and the whole restore
            # goes through without it (TASK-34100.16.1.2 AC#2).
            doc = archive_reader.verify_sealed(service.inspection(inspection))
            assert any(
                row.owner_id == "tokenizers.custom" for row in doc.producer_inventory
            )
            status = service.wait(service.start_restore(inspection, plan), timeout=180)
            assert status["state"] == "succeeded", dict(status)
            assert status["result"]["restoration_validated"] is True
            assert not shared.exists()
    finally:
        service.close()


def test_a_saved_citation_records_answer_backs_up_and_restores(tmp_path, monkeypatch):
    """TASK-50823: answering "Keep a record of which sources replies cite?"
    made every later backup end with ``backup_operation_failed``."""
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    source = tmp_path / "source" / "config.toml"
    source.parent.mkdir(mode=0o700)
    (tmp_path / "data" / "default_user").mkdir(parents=True, mode=0o700)
    source.write_text(
        f'[general]\nusers_name="default_user"\n[paths]\ndata_dir="{tmp_path / "data"}"\n'
    )
    source.chmod(0o600)
    answer = source.parent / "citation_records_choice.json"
    answer.write_text(
        '{"schema_version": 1, "answer": "keep", "answered_at": "2026-12-26T00:00:00Z"}'
    )
    answer.chmod(0o600)
    saved = answer.read_bytes()
    monkeypatch.setattr(
        bootstrap, "default_bootstrap_root", lambda: tmp_path / "bootstrap"
    )
    monkeypatch.setattr(owner_registry, "_adapters", {})
    options = {"allow_partial": True, "staging_parent": tmp_path}
    archive = tmp_path / "answer.tldw-backup.zip"
    restores = tmp_path / "restores"
    restores.mkdir(mode=0o700)
    service = RecoveryService(tmp_path / "control")

    def succeeded(operation):
        status = service.wait(operation, timeout=120)
        assert status["state"] == "succeeded", status["issues"]
        return operation

    try:
        _populate_required_dependencies(
            service.preview_backup((source,), options=options)
        )
        preview = service.preview_backup((source,), options=options)
        succeeded(
            service.start_backup(
                (source,),
                preview.scope_digest,
                archive,
                options=options,
                password=None,
            )
        )
        inspection = succeeded(service.start_inspection(archive, password=None))
        (slot,) = (
            row["logical_id"]
            for row in service.summary(inspection)["destination_slots"]
            if row["kind"] == "profile_base"
        )
        plan = service.preview_restore(
            inspection,
            mode="isolated",
            profile_bases={slot: restores / "answered"},
            external_destinations={},
            target=None,
            profile_names={slot: "Restored"},
        )
        succeeded(service.start_restore(inspection, plan))
    finally:
        service.close()
    (restored,) = restores.rglob(answer.name)
    assert restored.read_bytes() == saved
    assert answer.read_bytes() == saved


def test_public_capture_includes_legacy_mobile_and_referenced_artifact(
    tmp_path, monkeypatch
):
    """The public normal engine captures reviewed legacy participants coherently."""
    import json
    import sys

    from Tests.Backup_Recovery.mobile_consolidation_fixture import seed_legacy_mobile

    module = sys.modules[__name__]
    populate = _populate_required_dependencies
    capture_native = capture
    expected = {}

    def populate_with_legacy(preview):
        message = populate(preview)
        source = next(
            item.path.parent
            for item in preview.items
            if item.logical_id.endswith(":legacy-mobile")
        )
        expected.update(seed_legacy_mobile(source))
        return message

    def capture_with_assertions(*args, **kwargs):
        result = capture_native(*args, **kwargs)
        manifest = json.loads(result.manifest_bytes)
        files = {row["logical_id"]: row for row in manifest["files"]}
        legacy = [row for key, row in files.items() if key.endswith(":legacy-mobile")]
        assert {row["owner_id"] for row in legacy} == {
            "db.chachanotes.primary",
            "db.workspaces",
            "db.agent_runs",
        }
        artifact = next(
            item
            for item in result.inventory.items
            if item.path == expected["artifact_file"]
        )
        assert (
            result.root / files[artifact.logical_id]["payload"]
        ).read_bytes() == expected["artifact_file"].read_bytes()
        return result

    monkeypatch.setattr(module, "_populate_required_dependencies", populate_with_legacy)
    monkeypatch.setattr(module, "capture", capture_with_assertions)
    test_public_config_capture_and_publication_without_profile_rebinding(
        tmp_path, monkeypatch, False, False
    )
