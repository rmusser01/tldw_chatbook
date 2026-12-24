"""One backup parses the log of an earlier Replace once, not on every pass."""

from collections import Counter
from dataclasses import replace
from threading import Event

import pytest

from Tests.Backup_Recovery import test_publication_crashes as journal_cases
from Tests.Backup_Recovery.test_capture_service import _populate_required_dependencies
from Tests.Backup_Recovery.test_held_sqlite_rollback import replacement_case
from Tests.RuntimePolicy.test_server_credentials import FakeKeyring


def test_one_backup_parses_each_replace_record_once(
    tmp_path, monkeypatch, helper_resource_root
):
    """Each discovery pass opens seven new ``Journal`` objects for a completed
    Replace. Every one parsed its whole log: 7 times in the review and 28 times
    while the backup was made."""
    from tldw_chatbook.Backup_Recovery import credentials, crypto, journal, replacement
    from tldw_chatbook.Backup_Recovery.capture_service import capture, preview_capture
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


@pytest.mark.parametrize(
    "damage", [None, "tampered", "retyped", "reordered", "truncated"]
)
def test_shared_records_still_refuse_a_changed_log(tmp_path, damage):
    """TASK-40310's cases again, where a second journal starts from the records
    the first one parsed: each file is still read, and a changed one refused."""
    from tldw_chatbook.Backup_Recovery.journal import share_parsed_records

    with share_parsed_records():
        journal_cases.test_cached_journal_history_still_refuses_changed_records(
            tmp_path, damage
        )
