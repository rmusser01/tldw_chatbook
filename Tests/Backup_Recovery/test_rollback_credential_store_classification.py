"""Why a keyring-off Replace stopped after its journal (TASK-34100.16.1.3 AC#1).

These run the real rollback credential pass. ``credentials._credential_store``
is NOT patched in the keyring-off case: the shipped default store builder runs
against the null keyring, exactly as a ``PYTHON_KEYRING_BACKEND`` null profile
does. A null keyring has no secure backend, so the builder raises
``CredentialStoreUnavailable`` before any value is read. Before this task that
raise landed in ``_capture_record``'s broad ``except`` and every record read as
``unreadable``, which the user could neither fix nor tell apart from a locked
keychain.
"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
import toml

from tldw_chatbook.Backup_Recovery import credentials
from tldw_chatbook.Backup_Recovery.credentials import _material, process_credentials
from tldw_chatbook.Backup_Recovery.models import Inventory, StorageItem

# The shipped default: every fresh profile carries this [tldw_api] binding.
_SHIPPED = {"tldw_api": {"base_url": "http://127.0.0.1:8000"}}
_SERVER_PURPOSES = {"api_key", "bearer_token", "access_token", "refresh_token"}


@pytest.fixture
def null_keyring():
    import keyring
    from keyring.backends.null import Keyring

    previous = keyring.get_keyring()
    keyring.set_keyring(Keyring())
    try:
        yield
    finally:
        keyring.set_keyring(previous)


def _staged_config(tmp_path, content):
    staging = tmp_path / "stage"
    (staging / "payload").mkdir(mode=0o700, parents=True)
    staging.chmod(0o700)
    path = staging / "payload" / "config"
    path.write_bytes(toml.dumps(content).encode())
    path.chmod(0o600)
    inventory = Inventory(
        (StorageItem("config", "profile:p:config", path, "included", ()),),
        True,
        "scope",
        (),
    )
    return staging, inventory


def test_null_keyring_reports_store_unavailable_not_unreadable(tmp_path, null_keyring):
    from tldw_chatbook.runtime_policy.server_credentials import (
        CredentialStoreUnavailable,
        build_default_server_credential_store,
    )

    # The cause, first: the shipped builder refuses a null keyring outright.
    with pytest.raises(CredentialStoreUnavailable):
        build_default_server_credential_store()
    staging, inventory = _staged_config(tmp_path, _SHIPPED)

    issues = process_credentials(
        staging, inventory, mode="rollback", encrypted=True
    )

    assert not [code for code in issues if code.startswith("credential_unreadable:")]
    unavailable = [
        code for code in issues if code.startswith("credential_keychain_unavailable:")
    ]
    records = {row["id"]: row for row in _material(staging)}
    server = [row for row in records.values() if row["kind"] == "server"]
    assert {row["purpose"] for row in server} == _SERVER_PURPOSES
    # Review r2 (cr2-N1): the material keeps a version-1 status; the issue
    # code alone carries the cause.
    assert {row["status"] for row in records.values()} == {"unreadable"}
    # Each record is still reported: an unavailable keychain may hold values.
    assert sorted(unavailable) == sorted(
        "credential_keychain_unavailable:" + key for key in records
    )
    assert all("value" not in row for row in records.values())


def test_optional_generation_slots_stay_reported_when_the_store_is_unavailable(
    tmp_path, null_keyring
):
    """A slot the config does not name may still hold a key in the keychain."""
    staging, inventory = _staged_config(tmp_path, {"image_generation": {}})

    issues = process_credentials(
        staging, inventory, mode="rollback", encrypted=True
    )

    generation = [
        row for row in _material(staging) if row["kind"] == "generation"
    ]
    assert generation and {row["status"] for row in generation} == {"unreadable"}
    assert {
        "credential_keychain_unavailable:" + row["id"] for row in generation
    } <= set(issues)


def test_other_store_construction_errors_stay_unreadable(tmp_path, monkeypatch):
    """Only the documented no-secure-store refusal is called unavailable.

    A negative control, not RED-before evidence: it passes on base
    f566302143 too. It pins that the fix reclassifies nothing but
    ``CredentialStoreUnavailable``.
    """

    def broken():
        raise RuntimeError("synthetic-backend-secret")

    monkeypatch.setattr(credentials, "_credential_store", broken)
    staging, inventory = _staged_config(tmp_path, _SHIPPED)

    issues = process_credentials(
        staging, inventory, mode="rollback", encrypted=True
    )

    assert issues and all(code.startswith("credential_unreadable:") for code in issues)
    assert "synthetic-backend-secret" not in repr(issues)


def test_secure_keychain_without_server_values_reports_nothing(tmp_path, monkeypatch):
    """The secure-keychain case (an in-memory backend, never the real keychain).

    The four shipped server records only say where a password would be. A
    keychain that answers "nothing stored" proves there is none, so since
    TASK-48348 they are not credentials at all; before it they were reported
    ``missing``. An empty entry that a setting *names* still is, and Replace's
    Review settles it, which ``test_review_restore_credentials.py[secure]`` pins.
    """
    from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
    from tldw_chatbook.runtime_policy.server_credentials import (
        KeyringServerCredentialStore,
    )

    store = KeyringServerCredentialStore(keyring_backend=FakeKeyring())
    monkeypatch.setattr(credentials, "_credential_store", lambda: store)
    staging, inventory = _staged_config(tmp_path, _SHIPPED)

    issues = process_credentials(
        staging, inventory, mode="rollback", encrypted=True
    )

    assert not issues and not _material(staging), issues


def test_installing_a_credential_keeps_its_own_failure_code():
    """Review's per-row code is one nothing else raises (review r1, F3).

    ``plan_credential_scopes`` already raised a bare
    ``credential_store_unavailable`` when a restore installs the archive's
    captured server credentials and the store cannot be built. That failure
    has copy of its own since TASK-48430 (generic before); it must not pick up the Review row's copy ("…only a later rollback could not
    bring this value back"), which is false for a restore that stopped
    because the incoming credential could not be installed.
    """
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        credential_row_cause,
        issue_code,
        issue_message,
    )

    installing = issue_code(ValueError("credential_store_unavailable"))
    assert installing == "credential_store_unavailable"
    row = credential_row_cause("credential_keychain_unavailable")
    assert "No secure system keychain" in row
    assert issue_message(installing) != row


def test_restore_reports_a_keychain_unavailable_record_with_a_copied_code(
    tmp_path, null_keyring
):
    """``restore_credential_values`` names a status by a code that has copy.

    Review r1 (F5) found it built ``credential_unavailable`` (a code with no
    copy) from the material's ``unavailable`` status. Since review r2
    (cr2-N1) the material keeps version 1's ``unreadable`` for these records
    and only capture's issue code names the cause, so restore reports
    ``credential_unreadable``, as version-1 builds do for the same archive.
    """
    from tldw_chatbook.Backup_Recovery.credentials import (
        plan_credential_scopes,
        restore_credential_values,
    )
    from tldw_chatbook.Backup_Recovery.recovery_service import _CREDENTIAL_ROW_CAUSES

    staging, inventory = _staged_config(tmp_path, _SHIPPED)
    captured = process_credentials(staging, inventory, mode="include", encrypted=True)
    restored = restore_credential_values(staging, plan_credential_scopes(staging))
    assert captured and all(
        code.startswith("credential_keychain_unavailable:") for code in captured
    )
    ids = {code.split(":", 1)[1] for code in captured}
    assert {code.split(":", 1)[1] for code in restored} == ids
    assert all(code.startswith("credential_unreadable:") for code in restored)
    # Its copy is a Review row cause (code review item 1), not an issue code.
    assert "credential_unreadable" in _CREDENTIAL_ROW_CAUSES


# What version-1 builds (base f566302143, ``credentials._material``) accept as
# a record status. A status outside it makes them refuse the whole archive
# with ``unsupported_credential_material``.
_V1_STATUSES = frozenset({"captured", "missing", "unreadable", "locked"})


@pytest.mark.parametrize("mode", ["include", "rollback"])
def test_keychain_unavailable_material_stays_readable_by_version_1_builds(
    tmp_path, null_keyring, mode
):
    """Review r2 (cr2-N1): no new status in ``credential-recovery.json``.

    Create backup with credentials included, under the null keyring, wrote
    records with status ``unavailable``. Older builds accept only the four
    version-1 statuses, so restoring that archive there failed with
    ``unsupported_credential_material``. The material now keeps
    ``unreadable`` and the issue code alone says the keychain was unavailable.
    """
    import json

    staging, inventory = _staged_config(tmp_path, _SHIPPED)
    issues = process_credentials(staging, inventory, mode=mode, encrypted=True)
    data = json.loads((staging / "credential-recovery.json").read_text())

    assert data["version"] == 1 and data["mode"] == mode
    assert data["records"]
    assert {row["status"] for row in data["records"]} <= _V1_STATUSES
    assert set(issues) == {
        "credential_keychain_unavailable:" + row["id"] for row in data["records"]
    }
    # This build's reader is still exactly the version-1 reader on status.
    assert len(_material(staging)) == len(data["records"])
    data["records"][0]["status"] = "unavailable"
    (staging / "credential-recovery.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unsupported_credential_material"):
        _material(staging)


# Every cause Review can show for a listed credential (TASK-34100.16.1.3).
_ROW_CAUSES = (
    "credential_keychain_unavailable",
    "credential_missing",
    "credential_unreadable",
    "credential_unlock_required",
    "credential_manual_recovery_required",
    "credential_format_unreadable",
    "credential_skill_trust_manual_unlock_required",
    "credential_rag_definition_format_unsupported",
    "credential_connection_format_unsupported",
    "credential_processing_unavailable",
    "credential_scope_unsupported",
)


@pytest.mark.parametrize("code", _ROW_CAUSES)
def test_review_row_causes_do_not_become_issue_codes(code):
    """Review's per-row wording stays out of ``issue_code`` (code review item 1).

    ``_ISSUE_MESSAGES`` doubles as ``issue_code``'s allowlist. With Review's
    causes in it, a bare ``ValueError("credential_processing_unavailable")``
    from exclude-mode publication (staging.py, detached_layout.py), which an
    isolated restore with no safety copy can raise, or a bare
    ``credential_unlock_required`` from config decryption, rendered "The
    safety copy could not check credentials…" instead of the generic failure
    base f566302143 gave. The causes now live in their own table.
    """
    from tldw_chatbook.Backup_Recovery.recovery_service import issue_code

    assert issue_code(ValueError(code)) == "backup_operation_failed"

    from tldw_chatbook.Backup_Recovery.recovery_service import (
        credential_row_cause,
        issue_message,
    )

    assert credential_row_cause(code) != issue_message("backup_operation_failed")


def test_review_rows_name_codes_that_carry_no_record():
    """A code with no record id is named by its source (code review item 2).

    Codes such as ``credential_connection_format_unsupported`` carry no record
    id, so Review labelled them "Replace without: Saved settings": wrong for
    an MCP connections file, and for ``credential_processing_unavailable`` it
    read as if settings were dropped. ``credential_scope_unsupported`` also
    had no copy, so its cause heading was the generic failure.
    """
    from pathlib import Path

    from tldw_chatbook.Backup_Recovery.credential_review import _rows
    from tldw_chatbook.Backup_Recovery.models import StorageItem
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        credential_row_cause,
        issue_message,
    )

    rag = StorageItem("rag.definitions", "profile:p:rag", Path("/x/r.json"), "included", ())
    record = {
        "id": "a" * 64,
        "kind": "citation",
        "file": "payload/db",
    }
    rows, settled = _rows(
        (
            "credential_connection_format_unsupported",
            "credential_scope_unsupported",
            "credential_processing_unavailable",
            "credential_format_unreadable",
            "credential_rag_definition_format_unsupported:profile:p:rag",
            "credential_keychain_unavailable:" + "a" * 64,
            "credential_missing:" + "b" * 64,
        ),
        {record["id"]: record},
        {"payload/db": "db.chachanotes.primary"},
        (rag,),
    )
    labels = {row.code.split(":", 1)[0]: row.label for row in rows}
    assert labels["credential_connection_format_unsupported"] == (
        "Credentials named in MCP connections (MCP definitions)"
    )
    assert labels["credential_scope_unsupported"] == (
        "An MCP server's credential reference (MCP server settings)"
    )
    assert labels["credential_processing_unavailable"] == (
        "All credentials in this safety copy"
    )
    assert labels["credential_format_unreadable"] == (
        "Credentials in a settings file that could not be read"
    )
    assert labels["credential_rag_definition_format_unsupported"] == (
        "Retrieval definitions"
    )
    assert labels["credential_keychain_unavailable"] == (
        "Citation provenance key (Notes and chats)"
    )
    assert "Saved settings" not in labels.values()
    assert settled == ("credential_missing:" + "b" * 64,)
    generic = issue_message("backup_operation_failed")
    assert all(row.cause != generic for row in rows), [row.cause for row in rows]
    assert "MCP server" in credential_row_cause("credential_scope_unsupported")


@pytest.mark.parametrize("readable", [True, False])
def test_review_names_each_calendar_account(tmp_path, null_keyring, readable):
    """Two calendar passwords are told apart by account, with no URL secret.

    Before: both rows read "Credential (Calendar)". The record holds only an
    opaque keychain reference, so the name comes from the pass that lists it,
    and stays out of the credential material the safety copy would keep. A name
    that cannot be read costs its rows the name only.
    """
    from tldw_chatbook.Backup_Recovery.credential_review import (
        _label,
        _name_calendar_accounts,
    )
    from tldw_chatbook.Calendar_Interop.local_calendar_db import LocalCalendarDB

    accounts = (
        ("Work", "https://alice:url-secret@cal.example.com/dav/", "alice"),
        ("Home", "https://home.example.org/dav/", None),
        ("Broken", "https://[broken/dav/", "bob"),
        ("Two\nlines\x1b[31m\u2028end", "https://cal.example.net/", "eve\r\n"),
    )
    stage = tmp_path / "stage"
    (stage / "payload").mkdir(mode=0o700, parents=True)
    stage.chmod(0o700)
    path = stage / "payload" / "calendar"
    database = LocalCalendarDB(path)
    for index, (name, url, username) in enumerate(accounts):
        database.create_external_account(
            provider="caldav",
            display_name=name,
            server_url=url,
            username=username,
            secret_ref=f"caldav:{index:032x}",
        )
    database.close()
    if not readable:
        with closing(sqlite3.connect(path)) as raw, raw:
            raw.execute(
                "UPDATE external_calendar_accounts SET display_name=CAST(x'ff' AS TEXT)"
            )
    for suffix in ("-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)
    item = StorageItem("calendar.local", "profile:p:calendar", path, "included", ())
    found = []

    issues = process_credentials(
        stage,
        Inventory((item,), True, "scope", ()),
        mode="rollback",
        encrypted=True,
        calendar_accounts=found,
    )

    material = (stage / "credential-recovery.json").read_text()
    records = sorted(json.loads(material)["records"], key=lambda row: row["username"])
    assert len(issues) == len(records) == 4
    assert "example" not in material and "url-secret" not in material
    _name_calendar_accounts(found, records)
    labels = [_label(row, {"payload/calendar": "calendar.local"}) for row in records]
    if not readable:
        assert set(labels) == {"Calendar password for an account (Calendar)"}
        return
    assert labels == [
        "Calendar password for Work, alice at cal.example.com (Calendar)",
        "Calendar password for Home, home.example.org (Calendar)",
        "Calendar password for Broken, bob at an unnamed server (Calendar)",
        "Calendar password for Two lines [31m end, eve at cal.example.net (Calendar)",
    ]


@pytest.mark.parametrize("entry", ["unchanged", "changed", "gone", "unreadable"])
@pytest.mark.parametrize("kind", ["server", "citation", "personal_context"])
def test_undoing_an_interrupted_replace_needs_a_kept_values_entry_unchanged(
    monkeypatch, kind, entry
):
    """What the row for ``credential_manual_recovery_required`` tells the user."""
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery.rollback_credentials import prepare_credentials

    record = {
        "id": "1" * 64,
        "kind": kind,
        "remappable": False,
        "status": "captured",
        "value": "old",
    }

    def read_scope(row, store):
        if entry == "unreadable":
            raise RuntimeError("locked")
        return {"unchanged": "old", "changed": "new", "gone": None}[entry]

    monkeypatch.setattr(credentials, "_credential_store", lambda: None)
    monkeypatch.setattr(credentials, "_read_scope", read_scope)
    material = SimpleNamespace(records=lambda: [record])
    journal = SimpleNamespace(_records=lambda parent: [])

    if entry == "unchanged":
        # Nothing to plan: the entry the original settings name is still right.
        assert prepare_credentials(material, journal, None, None, None, None) is None
    else:
        with pytest.raises(ValueError, match="rollback_credential_scope_changed"):
            prepare_credentials(material, journal, None, None, None, None)


@pytest.mark.parametrize("kind", ["server", "citation", "personal_context"])
def test_a_later_rollback_leaves_a_kept_value_in_the_archive(monkeypatch, kind):
    """The other half of that row: no keychain entry is read or needed."""
    record = {
        "id": "1" * 64,
        "kind": kind,
        "remappable": False,
        "status": "captured",
        "value": "old",
    }
    monkeypatch.setattr(credentials, "_material", lambda staging: [record])
    monkeypatch.setattr(
        credentials, "_credential_store", lambda: pytest.fail("keychain opened")
    )

    plans = credentials.plan_credential_scopes(Path("unused"), fresh=True)

    assert json.loads(plans[record["id"]])["action"] == "retain"


@pytest.mark.parametrize("found", ["missing", "folder", "nothing"])
def test_review_never_reports_a_missing_file_as_nothing_found(
    tmp_path, monkeypatch, found
):
    """A file gone since the plan raises; only folders alone, or nothing, is empty."""
    from tldw_chatbook.Backup_Recovery import credential_review
    from tldw_chatbook.Backup_Recovery.restore_plan import RestorePlan

    path = tmp_path / "config.toml"
    if found == "folder":
        path.mkdir()
    item = StorageItem("config", "profile:p:config", path, "included", ())
    monkeypatch.setattr(
        credential_review, "_affected", lambda plan: () if found == "nothing" else (item,)
    )
    plan = RestorePlan(
        "a" * 64, "replace", (), (), (), "f", target=Inventory((item,), True, "s", ())
    )

    if found == "missing":
        with pytest.raises(FileNotFoundError):
            credential_review.review_rollback_credentials(plan, staging_parent=tmp_path)
    else:
        review = credential_review.review_rollback_credentials(
            plan, staging_parent=tmp_path
        )
        assert review.found == ()
    assert not list(tmp_path.glob("credential-review-*"))
