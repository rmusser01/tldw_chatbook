"""Review names the shared tokenizers folder an isolated restore needs.

TASK-34100.16.1.2 AC#1. Custom tokenizers live in one folder every profile
shares, ``~/.config/tldw_cli/tokenizers``. An isolated restore of an archive
that carries real ones publishes into that folder only when it already exists
as an empty owner-only folder. On a new machine it does not exist, so the
nearest existing parent, ``~/.config/tldw_cli``, overlaps recovery storage and
Review refused every folder the user picked with
``isolated_destination_parent_overlaps_control``: "Choose a folder beneath a
separate private restore directory", which names neither the folder nor the
cause (g161v5-rt/05-07). Creating the folder during the restore would mean a
mkdir in that control-storage parent, which ADR-126's isolated-parent rule
refuses, so Review now refuses with a code of its own whose copy names the
folder and the command that makes it; following it completes the restore.
"""

import json
import os
from threading import Event

import pytest

from Tests.Backup_Recovery.test_capture_service import _populate_required_dependencies
from tldw_chatbook.Backup_Recovery import bootstrap, owner_registry
from tldw_chatbook.Backup_Recovery.capture_service import capture, preview_capture

_CODE = "isolated_tokenizer_folder_required"

# A real tokenizer document: what ``tokenizers`` 0.22 writes for
# ``Tokenizer(models.WordLevel({"[UNK]": 0, "retained": 1}, unk_token="[UNK]"))``.
# Kept as text so the test needs no optional dependency (``tokenizers`` ships
# only with the omnivoice_tts extra, which CI's PR lanes do not install).
# Where the library is installed, ``install_tokenizer`` still validates it.
_WORDLEVEL_TOKENIZER_JSON = (
    '{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],'
    '"normalizer":null,"pre_tokenizer":null,"post_processor":null,'
    '"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,'
    '"retained":1},"unk_token":"[UNK]"}}'
)


@pytest.fixture
def tokenizer_archive(tmp_path, monkeypatch):
    """A sealed archive of a profile holding one real installed tokenizer."""
    from tldw_chatbook.Backup_Recovery import capture_service
    from tldw_chatbook.Backup_Recovery.archive_writer import write_archive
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
    document = tmp_path / "retained-tokenizer.json"
    document.write_text(_WORDLEVEL_TOKENIZER_JSON)
    manager = CustomTokenizerManager()
    assert manager.install_tokenizer(str(document), "retained-artifact")
    manager.add_mapping("unexecuted-retained-model", "retained-artifact")
    installed = source.parent / "tokenizers"
    expected = {path.name: path.read_bytes() for path in installed.iterdir()}
    assert "retained-artifact.json" in expected and "mappings.json" in expected
    options = {"allow_partial": True, "staging_parent": tmp_path}
    preview = preview_capture((source,), options=options, include_known_profiles=True)
    _populate_required_dependencies(preview)
    preview = preview_capture((source,), options=options, include_known_profiles=True)
    archive = tmp_path / "tokenizers.tldw-backup.zip"
    captured = capture(
        (source,),
        preview.scope_digest,
        archive,
        options=options,
        cancel=Event(),
        include_known_profiles=True,
    )
    manifest = json.loads(captured.manifest_bytes)
    assert {"tokenizers.custom"} <= {row["owner_id"] for row in manifest["files"]}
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
    return sealed.path, config, restores, expected


def _review(service, archive, restores):
    inspection = service.start_inspection(archive, password=None)
    assert service.wait(inspection, timeout=120)["state"] == "succeeded"
    summary = service.summary(inspection)
    assert "Custom tokenizers" in summary["owner_labels"]
    slots = [
        slot["logical_id"]
        for slot in summary["destination_slots"]
        if slot["kind"] == "profile_base"
    ]

    def review():
        return service.preview_restore(
            inspection,
            mode="isolated",
            profile_bases={slots[0]: restores / "old"},
            external_destinations={},
            target=None,
            profile_names={slots[0]: "Restored"},
        )

    return inspection, review


def test_review_names_the_missing_folder_and_its_remedy_completes_the_restore(
    tmp_path, tokenizer_archive
):
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        issue_message,
    )

    archive, config, restores, expected = tokenizer_archive
    shared = config / "tokenizers"
    assert not shared.exists()
    service = RecoveryService(config / "recovery" / "control")
    try:
        inspection, review = _review(service, archive, restores)
        with pytest.raises(ValueError) as refused:
            review()
        assert refused.value.args == (_CODE,)
        assert service.issue_code(refused.value) == _CODE
        message = issue_message(_CODE)
        assert "~/.config/tldw_cli/tokenizers" in message
        assert "mkdir -m 700 ~/.config/tldw_cli/tokenizers" in message
        assert not shared.exists(), "Review created the shared folder"

        shared.mkdir(mode=0o700)  # the remedy the message gives
        plan = review()
        status = service.wait(service.start_restore(inspection, plan), timeout=180)
        assert status["state"] == "succeeded", dict(status)
        assert status["result"]["restoration_validated"] is True
        assert {path.name: path.read_bytes() for path in shared.iterdir()} == expected
        assert shared.stat().st_mode & 0o777 == 0o700
    finally:
        service.close()


@pytest.mark.parametrize("folder", ["holds_files", "legacy_0755"])
def test_review_names_a_shared_folder_it_cannot_use(tmp_path, tokenizer_archive, folder):
    """An existing folder that is not empty and owner-only gets the same copy.

    Before: ``destination_exists`` ("Choose a new folder that does not already
    exist."), about a folder the user never chose.
    """
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    archive, config, restores, _ = tokenizer_archive
    shared = config / "tokenizers"
    if folder == "holds_files":
        shared.mkdir(mode=0o700)
        (shared / "own-tokenizer.json").write_text("{}")
    else:
        shared.mkdir(mode=0o755)
        os.chmod(shared, 0o755)
    service = RecoveryService(config / "recovery" / "control")
    try:
        _, review = _review(service, archive, restores)
        with pytest.raises(ValueError) as refused:
            review()
        assert refused.value.args == (_CODE,)
    finally:
        service.close()
    if folder == "holds_files":
        assert [path.name for path in shared.iterdir()] == ["own-tokenizer.json"]


@pytest.mark.parametrize(
    "groups",
    [("retrieval",), ("settings", "retrieval")],
    ids=["retrieval", "settings_retrieval"],
)
def test_group_scoped_archive_with_an_empty_legacy_root_restores(
    tmp_path, monkeypatch, groups
):
    """AC#2 with data groups: the empty root leaves the group scope too.

    Review round r1 (F8, TE-1). An archive scoped to data groups, or a restore
    that picks them, plans against the group's archive ids. The empty
    tokenizers root is dropped from the destinations, and its ids must leave
    those group ids as well, or Review refuses with
    ``data_group_destination_missing`` for a folder it chose not to publish.
    """
    from tldw_chatbook.Backup_Recovery import capture_service
    from tldw_chatbook.Backup_Recovery.archive_writer import write_archive
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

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
    # The empty 0755 folder earlier builds made when Console opened.
    (source.parent / "tokenizers").mkdir(mode=0o755)
    os.chmod(source.parent / "tokenizers", 0o755)
    options = {
        "allow_partial": True,
        "staging_parent": tmp_path,
        "data_groups": ("settings", "retrieval"),
    }
    preview = preview_capture((source,), options=options, include_known_profiles=True)
    _populate_required_dependencies(preview)
    preview = preview_capture((source,), options=options, include_known_profiles=True)
    assert any(
        item.owner == "tokenizers.custom" and item.status == "included_directory"
        for item in preview.items
    )
    archive = tmp_path / "grouped.tldw-backup.zip"
    captured = capture(
        (source,),
        preview.scope_digest,
        archive,
        options=options,
        cancel=Event(),
        include_known_profiles=True,
    )
    sealed = write_archive(captured, archive, password=None, cancel=Event())

    config = tmp_path / "new" / ".config" / "tldw_cli"
    config.mkdir(parents=True, mode=0o700)
    monkeypatch.setenv("HOME", str(tmp_path / "new"))
    monkeypatch.setattr(
        bootstrap, "default_bootstrap_root", lambda: config / "recovery-bootstrap"
    )
    restores = tmp_path / "new" / "restores"
    restores.mkdir(mode=0o700)
    shared = config / "tokenizers"
    service = RecoveryService(config / "recovery" / "control")
    try:
        inspection = service.start_inspection(sealed.path, password=None)
        assert service.wait(inspection, timeout=120)["state"] == "succeeded"
        slots = [
            slot["logical_id"]
            for slot in service.summary(inspection)["destination_slots"]
            if slot["kind"] == "profile_base"
        ]
        plan = service.preview_restore(
            inspection,
            mode="isolated",
            profile_bases={slots[0]: restores / "old"},
            external_destinations={},
            target=None,
            profile_names={slots[0]: "Restored"},
            data_groups=groups,
        )
        assert all(
            path != shared and shared not in path.parents
            for _, path in (*plan.destinations, *plan.restore)
        )
        status = service.wait(service.start_restore(inspection, plan), timeout=180)
        assert status["state"] == "succeeded", dict(status)
        assert status["result"]["restoration_validated"] is True
        assert not shared.exists()
    finally:
        service.close()


def test_tokenizer_folder_copy_is_not_posix_only():
    """Review r2 (cr2-N2): the remedy reads for every platform restore runs on.

    Backup and restore run on Windows too (``Utils/platform_files`` projects
    Windows ACLs onto the owner-only check), but the copy gave only
    ``mkdir -m 700`` / ``chmod 700``. It now states the requirement in
    platform-neutral words, names the Windows location, and labels the POSIX
    command as the macOS and Linux remedy.
    """
    from tldw_chatbook.Backup_Recovery.recovery_service import issue_message

    message = issue_message(_CODE)
    assert "accessible only to your user account" in message
    assert "%USERPROFILE%\\.config\\tldw_cli\\tokenizers" in message
    assert "On macOS and Linux: mkdir -m 700 ~/.config/tldw_cli/tokenizers" in message
    posix = message.index("On macOS and Linux:")
    assert "chmod 700" not in message[:posix]
    assert "mkdir" not in message[:posix]
