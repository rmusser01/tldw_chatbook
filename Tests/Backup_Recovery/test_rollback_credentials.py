"""Authenticated captured values restore into new scopes without shared writes."""

import inspect
import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest

from Tests.Backup_Recovery.test_held_sqlite_rollback import replacement_case
from Tests.Backup_Recovery.test_replacement import (
    _credential_candidate,
    profile_provider,
)
from tldw_chatbook.Backup_Recovery import (
    bootstrap,
    control_records,
    crypto,
    publication,
    replacement,
)
from tldw_chatbook.Backup_Recovery.isolated_restore import installation_client_id
from tldw_chatbook.Backup_Recovery.journal import Journal


@pytest.mark.parametrize(
    "event", ["rollback_credentials_planned", "rollback_credential_applied"]
)
def test_public_journal_refuses_caller_supplied_credential_progress(
    tmp_path, monkeypatch, event
):
    with (
        replacement_case(tmp_path, monkeypatch, prepared=False) as case,
        pytest.raises(ValueError, match="recovery_execution_required"),
    ):
        case[2].record(event, {})


@pytest.mark.parametrize(
    ("changed", "tree"), [("changed", False), ("deleted", False), ("changed", True)]
)
def test_authenticated_old_secret_restores_to_new_owner_reference(
    tmp_path, monkeypatch, helper_resource_root, changed, tree
):
    monkeypatch.setattr(crypto, "_package_resource_root", lambda: helper_resource_root)
    with replacement_case(tmp_path, monkeypatch, prepared=False, tree=tree) as case:
        candidate, plan, store, backend, targets = _credential_candidate(
            case, tmp_path, monkeypatch
        )
        originals = {
            path: path.read_bytes()
            for path in (
                case[4],
                case[5],
                targets,
                Path(str(case[4]) + "-wal"),
                Path(str(case[4]) + "-shm"),
            )
        }
        finalize = publication.finalize_candidate

        def stopped(*args, **kwargs):
            raise KeyboardInterrupt("actual publication completed")

        monkeypatch.setattr(publication, "finalize_candidate", stopped)
        with pytest.raises(KeyboardInterrupt):
            replacement.replace(
                plan,
                candidate,
                control_root=tmp_path / "control",
                rollback_password=b"rollback",
                cancel=Event(),
            )
        monkeypatch.setattr(publication, "finalize_candidate", finalize)
        if changed == "changed":
            profile_provider(store).store_scoped_credential(
                "peer", "api_key", "other-profile-new-value"
            )
        else:
            profile_provider(store).delete_scoped_credential("peer", "api_key")
        deleted = list(backend.deleted)
        pending, _ = bootstrap._records(tmp_path / "bootstrap")
        operation = pending[0]["operation_id"]
        assert (
            replacement.recover_replacement(
                operation,
                control_root=tmp_path / "control",
                action="rollback",
                rollback_password=b"rollback",
                cancel=Event(),
            )
            == "rolled_back"
        )
        row = json.loads(targets.read_text())["targets"][0]
        purpose = row["auth_reference"].removeprefix("keyring:")
        assert purpose.startswith("recovery_")
        assert (
            profile_provider(store)._get_credential_secret("peer", purpose)
            == "current-shared-secret"
        )
        assert profile_provider(store)._get_credential_secret("peer", "api_key") == (
            "other-profile-new-value" if changed == "changed" else None
        )
        assert backend.deleted[: len(deleted)] == deleted
        assert all(
            service == store.service_name
            and re.fullmatch(r"__credential_refs__:[0-9a-f]{32}:[0-9]+", username)
            for service, username in backend.deleted[len(deleted) :]
        )
        previous = json.loads(originals[targets])
        previous["targets"][0]["auth_reference"] = "keyring:" + purpose
        assert json.loads(targets.read_text()) == previous
        assert all(
            path.read_bytes() == value
            for path, value in originals.items()
            if path != targets
        )
        journal = Journal(tmp_path / "control", operation)
        with journal._locked(exclusive=False) as parent:
            records = journal._records(parent)
        assert records[-1].event == "rolled_back"
        assert bootstrap.startup_permission(case[5], tmp_path / "bootstrap")[0]


@contextmanager
def _interrupted(
    tmp_path, monkeypatch, helper, *, second=False, tree=False, kept=False
):
    monkeypatch.setattr(crypto, "_package_resource_root", lambda: helper)
    with replacement_case(tmp_path, monkeypatch, prepared=False, tree=tree) as case:
        candidate, plan, store, backend, targets = _credential_candidate(
            case, tmp_path, monkeypatch
        )
        if second or kept:
            from tldw_chatbook.Backup_Recovery.models import StorageItem
            from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
            from tldw_chatbook.Backup_Recovery.staging import stage_restore

            archive = replacement._acquired_source(candidate, plan, Event())
            target = plan.target
            if second:
                document = json.loads(targets.read_bytes())
                document["targets"].append(
                    {
                        "server_id": "second",
                        "base_url": "https://second.invalid",
                        "auth_reference": "keyring:api_key",
                    }
                )
                targets.write_text(json.dumps(document))
                profile_provider(store).store_scoped_credential(
                    "second", "api_key", "second-captured-secret"
                )
            if kept:
                # The restore leaves this file alone, as it does kept settings.
                path = case[5].with_name("kept.toml")
                path.write_bytes(b"[state]\nselection=17\n")
                path.chmod(0o600)
                item = StorageItem("ui.state", "kept", path, "included", ())
                target = replace(target, items=(*target.items, item))
            plan = plan_restore(
                archive,
                mode="replace",
                destinations=dict((*plan.destinations, *plan.selectors)),
                target=target,
                safety_scope=("kept",) if kept else (),
                profile_names=dict(plan.profile_names),
                acknowledged_credential_issues=plan.acknowledged_credential_issues,
            )
            candidate = stage_restore(
                archive, plan, tmp_path / "second-candidate", Event()
            )
        original = targets.read_bytes()
        finalize = publication.finalize_candidate

        def stopped(*args, **kwargs):
            raise KeyboardInterrupt("actual forward publication")

        monkeypatch.setattr(publication, "finalize_candidate", stopped)
        with pytest.raises(KeyboardInterrupt):
            replacement.replace(
                plan,
                candidate,
                control_root=tmp_path / "control",
                rollback_password=b"rollback",
                cancel=Event(),
            )
        monkeypatch.setattr(publication, "finalize_candidate", finalize)
        pending, _ = bootstrap._records(tmp_path / "bootstrap")
        yield case, store, backend, targets, original, pending[0]["operation_id"]


def _recover(tmp_path, operation, action="rollback"):
    return replacement.recover_replacement(
        operation,
        control_root=tmp_path / "control",
        action=action,
        rollback_password=b"rollback",
        cancel=Event(),
    )


def _records(tmp_path, operation):
    journal = Journal(tmp_path / "control", operation)
    with journal._locked(exclusive=False) as parent:
        return journal._records(parent)


@pytest.mark.parametrize(
    "boundary", ["originals_validated", "rollback_activation_recorded"]
)
def test_late_old_scope_drift_requires_new_terminal_proof(
    tmp_path, monkeypatch, helper_resource_root, boundary
):
    with _interrupted(tmp_path, monkeypatch, helper_resource_root) as (
        _case,
        store,
        _backend,
        targets,
        original,
        operation,
    ):
        append = Journal._append

        def interrupted(self, parent, event, evidence):
            append(self, parent, event, evidence)
            if event == boundary:
                raise KeyboardInterrupt("actual reverse proof written")

        monkeypatch.setattr(Journal, "_append", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _recover(tmp_path, operation)
        monkeypatch.setattr(Journal, "_append", append)
        assert targets.read_bytes() == original
        profile_provider(store).store_scoped_credential(
            "peer", "api_key", "late-foreign-value"
        )
        assert _recover(tmp_path, operation) == "rolled_back"
        rows = _records(tmp_path, operation)
        last_plan = next(
            row for row in rows if row.event == "rollback_credentials_planned"
        )
        phase = rows[rows.index(last_plan) + 1 :]
        assert [row.event for row in phase][-3:] == [
            "originals_validated",
            "rollback_activation_recorded",
            "rolled_back",
        ]
        purpose = json.loads(targets.read_bytes())["targets"][0][
            "auth_reference"
        ].removeprefix("keyring:")
        assert (
            profile_provider(store)._get_credential_secret("peer", purpose)
            == "current-shared-secret"
        )
        assert (
            profile_provider(store)._get_credential_secret("peer", "api_key")
            == "late-foreign-value"
        )
        assert len(installation_client_id()) == 32


@pytest.mark.parametrize("unavailable", ["old_only", "backend"])
def test_backend_unavailability_never_authorizes_shared_write(
    tmp_path, monkeypatch, helper_resource_root, unavailable
):
    from tldw_chatbook.Backup_Recovery import credentials

    with _interrupted(tmp_path, monkeypatch, helper_resource_root) as (
        case,
        store,
        _backend,
        targets,
        _original,
        operation,
    ):
        read = credentials._read_scope

        def failing(record, selected):
            if unavailable == "backend" or record["purpose"] == "api_key":
                raise RuntimeError("test backend failure")
            return read(record, selected)

        monkeypatch.setattr(credentials, "_read_scope", failing)
        before = {path: path.read_bytes() for path in (case[4], case[5], targets)}
        if unavailable == "backend":
            with pytest.raises(
                ValueError, match="rollback_credential_store_unavailable"
            ):
                _recover(tmp_path, operation)
            assert all(path.read_bytes() == value for path, value in before.items())
            assert not any(
                row.event == "rollback_credentials_planned"
                for row in _records(tmp_path, operation)
            )
            assert not bootstrap.startup_permission(case[5], tmp_path / "bootstrap")[0]
        else:
            assert _recover(tmp_path, operation) == "rolled_back"
            purpose = json.loads(targets.read_bytes())["targets"][0][
                "auth_reference"
            ].removeprefix("keyring:")
            assert (
                profile_provider(store)._get_credential_secret("peer", purpose)
                == "current-shared-secret"
            )
        assert (
            profile_provider(store)._get_credential_secret("peer", "api_key")
            == "current-shared-secret"
        )


class _PersistentKeyring:
    """Owned test backend; actual store operations survive abrupt child exit."""

    def __init__(self, path):
        self.path = Path(path)

    def get_password(self, service, username):
        return next(
            (
                value
                for owner, user, value in json.loads(self.path.read_text())
                if (owner, user) == (service, username)
            ),
            None,
        )

    def set_password(self, service, username, value):
        rows = [
            row
            for row in json.loads(self.path.read_text())
            if row[:2] != [service, username]
        ]
        rows.append([service, username, value])
        with self.path.open("w") as stream:
            json.dump(rows, stream)
            stream.flush()
            os.fsync(stream.fileno())

    def delete_password(self, service, username):
        raise AssertionError("recovery must not delete credential scopes")


# Importing this test module in a child also loads application config through
# its helper imports, creating directories during the protected recovery phase.
_CHILD = (
    r"""
import os,sys,json
from pathlib import Path
from threading import Event
from Tests.network_guard import install,blocked_attempts
install()
"""
    + inspect.getsource(_PersistentKeyring)
    + r"""
from tldw_chatbook.Backup_Recovery import bootstrap,crypto,credentials,publication,replacement
from tldw_chatbook.Backup_Recovery.journal import Journal
from tldw_chatbook.runtime_policy.server_credentials import KeyringServerCredentialStore
root,helper,operation,boundary=sys.argv[1:]
root=Path(root)
bootstrap.default_bootstrap_root=lambda:root/'bootstrap'
crypto._package_resource_root=lambda:Path(helper)
store=KeyringServerCredentialStore(keyring_backend=_PersistentKeyring(root/'backend.json'))
credentials._credential_store=lambda:store
if boundary=='value_write':
 original=store._keyring.set_password
 def write(*args):
  original(*args);os._exit(91)
 store._keyring.set_password=write
if boundary in ('rollback_credentials_planned','rollback_credential_applied','originals_validated','rollback_activation_recorded'):
 original=Journal._append
 def append(self,parent,event,evidence):
  original(self,parent,event,evidence)
  if event==boundary:os._exit(91)
 Journal._append=append
if boundary.startswith('credential_'):
 original=publication._reverse_native_move
 def move(intent):
  original(intent)
  if intent.step==boundary:os._exit(91)
 publication._reverse_native_move=move
result=replacement.recover_replacement(operation,control_root=root/'control',action='rollback',rollback_password=b'rollback',cancel=Event())
assert result=='rolled_back',result
from tldw_chatbook.Backup_Recovery.isolated_restore import installation_client_id
assert len(installation_client_id())==32
assert not blocked_attempts(),blocked_attempts()
print(result)
"""
)


def _child(tmp_path, helper, operation, boundary, expected):
    log = tmp_path / ("recovery-" + (boundary or "finished") + ".log")
    with log.open("w+") as stream:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                _CHILD,
                str(tmp_path),
                str(helper),
                operation,
                boundary,
            ],
            stdout=stream,
            stderr=stream,
            timeout=45,
            check=False,
        )
        stream.seek(0)
        assert result.returncode == expected, stream.read()[-8000:]


@pytest.mark.parametrize(
    "boundary",
    [
        "rollback_credentials_planned",
        "value_write",
        "rollback_credential_applied",
        "credential_publish",
        "credential_retire",
    ],
)
def test_fresh_process_kill_reuses_exact_planned_scope(
    tmp_path, monkeypatch, helper_resource_root, boundary
):
    from tldw_chatbook.runtime_policy.server_credentials import (
        KeyringServerCredentialStore,
    )

    with _interrupted(tmp_path, monkeypatch, helper_resource_root) as (
        case,
        store,
        backend,
        targets,
        _original,
        operation,
    ):
        if boundary == "credential_retire":
            append = Journal._append

            def interrupted(self, parent, event, evidence):
                append(self, parent, event, evidence)
                if event == "originals_validated":
                    raise KeyboardInterrupt("originals are live before late amendment")

            monkeypatch.setattr(Journal, "_append", interrupted)
            with pytest.raises(KeyboardInterrupt):
                _recover(tmp_path, operation)
            monkeypatch.setattr(Journal, "_append", append)
        profile_provider(store).store_scoped_credential(
            "peer", "api_key", "foreign-shared-value"
        )
        saved = tmp_path / "backend.json"
        saved.write_text(
            json.dumps([[*key, value] for key, value in backend.values.items()])
        )
        saved.chmod(0o600)
        _child(tmp_path, helper_resource_root, operation, boundary, 91)
        rows = _records(tmp_path, operation)
        intended = next(
            row.evidence for row in rows if row.event == "rollback_credentials_planned"
        )
        purpose = next(iter(intended["scopes"].values()))["purpose"]
        assert not bootstrap.startup_permission(case[5], tmp_path / "bootstrap")[0]
        _child(tmp_path, helper_resource_root, operation, "", 0)
        assert (
            json.loads(targets.read_bytes())["targets"][0]["auth_reference"]
            == "keyring:" + purpose
        )
        actual = KeyringServerCredentialStore(keyring_backend=_PersistentKeyring(saved))
        assert (
            profile_provider(actual)._get_credential_secret("peer", purpose)
            == "current-shared-secret"
        )
        assert (
            profile_provider(actual)._get_credential_secret("peer", "api_key")
            == "foreign-shared-value"
        )
        rows = _records(tmp_path, operation)
        assert sum(row.event == "rollback_credentials_planned" for row in rows) == 1
        assert rows[-1].event == "rolled_back"


@pytest.mark.parametrize(
    ("boundary", "damage"),
    [
        ("rollback_credentials_planned", "foreign"),
        ("rollback_credential_applied", "missing"),
        ("rollback_credentials_planned", "candidate"),
    ],
)
def test_interrupted_plan_rejects_changed_value_or_candidate(
    tmp_path, monkeypatch, helper_resource_root, boundary, damage
):
    with _interrupted(tmp_path, monkeypatch, helper_resource_root) as (
        case,
        store,
        _backend,
        targets,
        _original,
        operation,
    ):
        profile_provider(store).store_scoped_credential(
            "peer", "api_key", "foreign-shared-value"
        )
        before = {path: path.read_bytes() for path in (case[4], case[5], targets)}
        append = Journal._append

        def interrupted(self, parent, event, evidence):
            append(self, parent, event, evidence)
            if event == boundary:
                raise KeyboardInterrupt("durable credential progress")

        monkeypatch.setattr(Journal, "_append", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _recover(tmp_path, operation)
        monkeypatch.setattr(Journal, "_append", append)
        rows = _records(tmp_path, operation)
        plan = next(
            row.evidence for row in rows if row.event == "rollback_credentials_planned"
        )
        purpose = next(iter(plan["scopes"].values()))["purpose"]
        if damage == "foreign":
            profile_provider(store).store_scoped_credential(
                "peer", purpose, "other-owner-value"
            )
        elif damage == "missing":
            profile_provider(store).delete_scoped_credential("peer", purpose)
        else:
            Path(plan["artifacts"][0]["candidate"]["path"]).write_text('{"targets":[]}')
        with pytest.raises(
            ValueError, match="rollback_(credential_value_changed|originals_unverified)"
        ):
            _recover(tmp_path, operation)
        assert all(path.read_bytes() == value for path, value in before.items())
        assert not bootstrap.startup_permission(case[5], tmp_path / "bootstrap")[0]
        assert (
            profile_provider(store)._get_credential_secret("peer", "api_key")
            == "foreign-shared-value"
        )
        # ADR-435: no file has moved back yet, so Finish is still a way out.
        assert _recover(tmp_path, operation, "finish") == "committed"


def test_private_candidate_capacity_refuses_before_values_or_reverse_effects(
    tmp_path, monkeypatch, helper_resource_root
):
    from tldw_chatbook.Backup_Recovery import space

    with _interrupted(tmp_path, monkeypatch, helper_resource_root) as (
        case,
        store,
        backend,
        targets,
        _original,
        operation,
    ):
        profile_provider(store).store_scoped_credential(
            "peer", "api_key", "foreign-shared-value"
        )
        before = {path: path.read_bytes() for path in (case[4], case[5], targets)}
        values = dict(backend.values)
        check = space.require_capacity

        def full(requirements):
            if any("retained" in str(path) for path in requirements):
                raise ValueError("insufficient_space")
            check(requirements)

        monkeypatch.setattr(space, "require_capacity", full)
        with pytest.raises(ValueError, match="insufficient_space"):
            _recover(tmp_path, operation)
        assert backend.values == values
        assert all(path.read_bytes() == value for path, value in before.items())
        assert not any(
            row.event == "rollback_credentials_planned"
            for row in _records(tmp_path, operation)
        )


def test_actual_installed_rejection_uses_authenticated_value_in_same_session(
    tmp_path, monkeypatch, helper_resource_root
):
    monkeypatch.setattr(crypto, "_package_resource_root", lambda: helper_resource_root)
    with replacement_case(tmp_path, monkeypatch, prepared=False) as case:
        candidate, plan, store, _backend, targets = _credential_candidate(
            case, tmp_path, monkeypatch
        )
        validate = publication._validate_installed

        def reject(*args, **kwargs):
            validate(*args, **kwargs)
            profile_provider(store).store_scoped_credential(
                "peer", "api_key", "foreign-shared-value"
            )
            raise ValueError("actual installed validation rejection")

        monkeypatch.setattr(publication, "_validate_installed", reject)
        sessions = []
        reverse = replacement._rollback_replacement

        def checked(journal, prepared, session, material, cancel):
            assert session is material.session
            session._check()
            assert not bootstrap.startup_permission(case[5], tmp_path / "bootstrap")[0]
            sessions.append(session)
            return reverse(journal, prepared, session, material, cancel)

        monkeypatch.setattr(replacement, "_rollback_replacement", checked)
        with pytest.raises(ValueError, match="replacement_rolled_back"):
            replacement.replace(
                plan,
                candidate,
                control_root=tmp_path / "control",
                rollback_password=b"rollback",
                cancel=Event(),
            )
        assert len(sessions) == 1
        purpose = json.loads(targets.read_bytes())["targets"][0][
            "auth_reference"
        ].removeprefix("keyring:")
        assert (
            profile_provider(store)._get_credential_secret("peer", purpose)
            == "current-shared-secret"
        )
        assert (
            profile_provider(store)._get_credential_secret("peer", "api_key")
            == "foreign-shared-value"
        )
        assert bootstrap.startup_permission(case[5], tmp_path / "bootstrap")[0]


def test_second_amendment_preserves_prior_scope_and_raw_original(
    tmp_path, monkeypatch, helper_resource_root
):
    with _interrupted(tmp_path, monkeypatch, helper_resource_root, second=True) as (
        _case,
        store,
        _backend,
        targets,
        original,
        operation,
    ):
        profile_provider(store).store_scoped_credential(
            "peer", "api_key", "first-foreign"
        )
        append = Journal._append

        def stopped(self, parent, event, evidence):
            append(self, parent, event, evidence)
            if event == "rollback_activation_recorded":
                raise KeyboardInterrupt("first credential-aware rollback validation")

        monkeypatch.setattr(Journal, "_append", stopped)
        with pytest.raises(KeyboardInterrupt):
            _recover(tmp_path, operation)
        monkeypatch.setattr(Journal, "_append", append)
        first = json.loads(targets.read_bytes())["targets"][0]["auth_reference"]
        profile_provider(store).store_scoped_credential(
            "second", "api_key", "second-foreign"
        )
        assert _recover(tmp_path, operation) == "rolled_back"
        active = json.loads(targets.read_bytes())["targets"]
        assert active[0]["auth_reference"] == first
        assert [
            profile_provider(store)._get_credential_secret(
                row["server_id"], row["auth_reference"].removeprefix("keyring:")
            )
            for row in active
        ] == ["current-shared-secret", "second-captured-secret"]
        rows = _records(tmp_path, operation)
        assert sum(row.event == "rollback_credentials_planned" for row in rows) == 2
        prepared = next(row.evidence for row in rows if row.event == "prepared")
        artifact = next(
            row for row in prepared["artifacts"] if row["target"] == str(targets)
        )
        assert Path(artifact["retained"]).read_bytes() == original
        assert any(
            row.event == "move_intended"
            and row.evidence["step"] == "credential_unpublish"
            for row in rows
        )


def test_missing_previously_applied_carried_scope_refuses(
    tmp_path, monkeypatch, helper_resource_root
):
    with _interrupted(tmp_path, monkeypatch, helper_resource_root, second=True) as (
        case,
        store,
        backend,
        targets,
        _original,
        operation,
    ):
        profile_provider(store).store_scoped_credential(
            "peer", "api_key", "first-foreign"
        )
        append = Journal._append

        def first_stop(self, parent, event, evidence):
            append(self, parent, event, evidence)
            if event == "rollback_activation_recorded":
                raise KeyboardInterrupt("first activation durable")

        monkeypatch.setattr(Journal, "_append", first_stop)
        with pytest.raises(KeyboardInterrupt):
            _recover(tmp_path, operation)
        monkeypatch.setattr(Journal, "_append", append)
        purpose = json.loads(targets.read_bytes())["targets"][0][
            "auth_reference"
        ].removeprefix("keyring:")
        assert (
            profile_provider(store)._get_credential_secret("peer", purpose)
            == "current-shared-secret"
        )
        profile_provider(store).store_scoped_credential(
            "second", "api_key", "second-foreign"
        )

        def second_stop(self, parent, event, evidence):
            append(self, parent, event, evidence)
            if event == "rollback_credentials_planned":
                raise KeyboardInterrupt("second amendment durable before new receipts")

        monkeypatch.setattr(Journal, "_append", second_stop)
        with pytest.raises(KeyboardInterrupt):
            _recover(tmp_path, operation)
        monkeypatch.setattr(Journal, "_append", append)
        rows = _records(tmp_path, operation)
        assert sum(row.event == "rollback_credentials_planned" for row in rows) == 2
        assert rows[-1].event == "rollback_credentials_planned"
        profile_provider(store).delete_scoped_credential("peer", purpose)
        before = targets.read_bytes()
        values = dict(backend.values)
        try:
            outcome = _recover(tmp_path, operation)
        except ValueError as error:
            assert str(error) == "rollback_credential_value_changed"
            assert (
                profile_provider(store)._get_credential_secret("peer", purpose) is None
            )
            assert targets.read_bytes() == before
            assert backend.values == values
            assert not bootstrap.startup_permission(case[5], tmp_path / "bootstrap")[0]
            assert (
                _records(tmp_path, operation)[-1].event
                == "rollback_credentials_planned"
            )
        else:
            assert False, (
                "unexpected recovery",
                outcome,
                "deleted applied scope recreated",
                profile_provider(store)._get_credential_secret("peer", purpose),
                "terminal",
                _records(tmp_path, operation)[-1].event,
            )


_CALDAV_REF = "caldav:" + "1" * 32
_CALDAV_KEY = ("tldw_chatbook.calendar.caldav", _CALDAV_REF)


def _leave_calendar_wal(source, wal):
    """Update the account in a process that dies, as a crash would, before closing."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os,sqlite3,sys; os.umask(0o077); "
            "c=sqlite3.connect(sys.argv[1]); c.execute('PRAGMA journal_mode=WAL'); "
            "c.execute('PRAGMA wal_autocheckpoint=0'); "
            # The identity fields still match, so the archive comparison alone
            # cannot notice this change.
            "c.execute(\"UPDATE external_calendar_accounts SET display_name='WAL-only'\"); "
            "c.commit(); "
            "mode={'empty':'TRUNCATE','checkpointed':'PASSIVE'}.get(sys.argv[2]); "
            "mode and c.execute(f'PRAGMA wal_checkpoint({mode})').fetchone(); "
            "os._exit(0)",
            str(source),
            wal,
        ],
        check=True,
        timeout=60,
    )
    for suffix in ("", "-wal", "-shm"):
        Path(str(source) + suffix).chmod(0o600)
    assert bool(Path(str(source) + "-wal").stat().st_size) is (wal != "empty")


@contextmanager
def _caldav_case(tmp_path, monkeypatch, helper, leave=None):
    """Prepare a Replace of a profile holding a live CalDAV account.

    ``leave`` may change the closed calendar before the profile is captured.
    """
    from types import SimpleNamespace

    from Tests.Calendar.test_local_caldav_db_and_recovery import _FakeCalDavKeyring
    from tldw_chatbook.Backup_Recovery import credentials
    from tldw_chatbook.Backup_Recovery.models import StorageItem
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore
    from tldw_chatbook.Calendar_Interop.local_calendar_db import LocalCalendarDB

    monkeypatch.setattr(crypto, "_package_resource_root", lambda: helper)
    backend = _FakeCalDavKeyring()
    backend.values[_CALDAV_KEY] = "captured-old-secret"
    monkeypatch.setattr(
        credentials, "_credential_store", lambda: SimpleNamespace(_keyring=backend)
    )

    def calendar(live):
        source = live / "data" / "Local" / "tldw_chatbook_calendar.db"
        source.parent.mkdir(mode=0o700, parents=True)
        store = LocalCalendarDB(source)
        store.create_external_account(
            provider="caldav",
            display_name="Work",
            server_url="https://cal.example.com/dav/",
            username="alice",
            secret_ref=_CALDAV_REF,
        )
        store.close()
        if leave is not None:
            leave(source)
        key = "profile:profile:calendar.local"
        return (
            StorageItem(
                "calendar.local", key, source, "included", (), shared_group="calendar"
            ),
            *(
                StorageItem(
                    "sqlite.transient",
                    "calendar" + suffix,
                    Path(str(source) + suffix),
                    "intentionally_excluded",
                    (key,),
                )
                for suffix in ("-wal", "-shm")
            ),
        )

    with replacement_case(
        tmp_path, monkeypatch, prepared=False, extras=calendar
    ) as case:
        archive = replacement._acquired_source(case[0], case[1], Event())
        plan = plan_restore(
            archive,
            mode="replace",
            destinations=dict((*case[1].destinations, *case[1].selectors)),
            target=case[1].target,
            profile_names=dict(case[1].profile_names),
            acknowledged_credential_issues=("credential_format_unreadable",),
        )
        candidate = stage_restore(archive, plan, tmp_path / "reviewed", Event())

        def replace():
            return replacement.replace(
                plan,
                candidate,
                control_root=tmp_path / "control",
                rollback_password=b"rollback",
                cancel=Event(),
            )

        live = next(
            item.path for item in plan.target.items if item.owner == "calendar.local"
        )
        yield plan, backend, live, replace


def _assert_caldav_remapped(backend, live, name="WAL-only"):
    with closing(sqlite3.connect(f"file:{live}?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT secret_ref, display_name FROM external_calendar_accounts"
        ).fetchall()
    ((ref, found),) = rows
    assert re.fullmatch(r"caldav:recovery_[0-9a-f]{32}", ref)
    assert found == name
    assert backend.values == {
        _CALDAV_KEY: "someone-elses-new-secret",
        (_CALDAV_KEY[0], ref): "captured-old-secret",
    }


@pytest.mark.parametrize(
    "wal",
    [
        "none",
        "frames",
        "checkpointed",
        "empty",
        "unmoved",
        "published",
        "published_empty",
        "same_slot",
    ],
)
def test_caldav_rollback_refuses_only_a_replayable_calendar_wal(
    tmp_path, monkeypatch, helper_resource_root, wal
):
    """TASK-48342: SQLite would replay the WAL over the remapped account row.

    By default the WAL is retained with the original, under an unrelated hashed
    name. ``unmoved`` appears after preparation, beside the original that was not
    moved yet. ``published`` appears beside the published replacement, where
    rollback puts the original back; ``published_empty`` is the same, but harmless.
    ``same_slot`` needs no remap, so its WAL must not stop the rollback.
    ``none``, ``empty`` and ``published_empty`` run the whole remap (TASK-48343).
    """
    late = wal == "unmoved" or wal.startswith("published")

    def leave(source):
        if wal == "empty":
            # Free pages push the file past the 16 MiB staged-text limit. One case
            # is enough: every copy of this file stays in the temp folder.
            with closing(sqlite3.connect(source)) as db:
                db.execute("CREATE TABLE pad(value)")
                db.execute("INSERT INTO pad VALUES (zeroblob(?))", (17 * 1024**2,))
                db.execute("DROP TABLE pad")
                db.commit()
        _leave_calendar_wal(source, wal)
        assert wal != "empty" or source.stat().st_size > 16 * 1024**2

    with _caldav_case(
        tmp_path,
        monkeypatch,
        helper_resource_root,
        None if late or wal == "none" else leave,
    ) as (_plan, backend, live, replace):

        def stopped(*args, **kwargs):
            raise KeyboardInterrupt("replacement interrupted")

        with monkeypatch.context() as patch:
            step = "publish_candidate" if wal == "unmoved" else "finalize_candidate"
            patch.setattr(publication, step, stopped)
            with pytest.raises(KeyboardInterrupt):
                replace()
        if wal == "published_empty":
            # A real process would also rewrite the published calendar, which the
            # rollback then refuses for its own reasons.
            Path(str(live) + "-wal").touch(mode=0o600)
        elif late:
            _leave_calendar_wal(live, wal)
        files = {path: path.read_bytes() for path in live.parent.iterdir()}
        pending, _ = bootstrap._records(tmp_path / "bootstrap")
        operation = pending[0]["operation_id"]
        if wal == "same_slot":
            before = dict(backend.values)
            assert _recover(tmp_path, operation) == "rolled_back"
            assert backend.values == before
            with closing(sqlite3.connect(live)) as db:
                assert db.execute(
                    "SELECT secret_ref, display_name FROM external_calendar_accounts"
                ).fetchall() == [(_CALDAV_REF, "WAL-only")]
            return
        # The old slot changed, so this rollback must remap the account.
        backend.values[_CALDAV_KEY] = "someone-elses-new-secret"
        if wal in {"none", "empty", "published_empty"}:
            assert _recover(tmp_path, operation) == "rolled_back"
            name = "WAL-only" if wal == "empty" else "Work"
            _assert_caldav_remapped(backend, live, name)
            assert _records(tmp_path, operation)[-1].event == "rolled_back"
            assert bootstrap.startup_permission(
                tmp_path / "live" / "config.toml", tmp_path / "bootstrap"
            )[0]
            return
        before = dict(backend.values)
        events = [row.event for row in _records(tmp_path, operation)]
        # A log beside the published copy is refused for any database (TASK-48505).
        refusal = (
            "rollback_sqlite_sidecar_present"
            if wal == "published"
            else "credential_sidecar_unprocessed"
        )
        with pytest.raises(ValueError, match=f"^{refusal}$"):
            _recover(tmp_path, operation)
        assert backend.values == before
        assert {path: path.read_bytes() for path in live.parent.iterdir()} == files
        assert [row.event for row in _records(tmp_path, operation)] == events


@pytest.mark.parametrize("moved", [False, True])
def test_finish_before_publication_needs_the_calendar_wal_in_place(
    tmp_path, monkeypatch, helper_resource_root, moved
):
    """Docs/Backup-and-Recovery.md: never tell the reader to move these files."""
    with _caldav_case(
        tmp_path,
        monkeypatch,
        helper_resource_root,
        lambda source: _leave_calendar_wal(source, "frames"),
    ) as (_plan, backend, live, replace):

        def stopped(*args, **kwargs):
            raise KeyboardInterrupt("replacement interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(publication, "publish_candidate", stopped)
            with pytest.raises(KeyboardInterrupt):
                replace()
        pending, _ = bootstrap._records(tmp_path / "bootstrap")
        operation = pending[0]["operation_id"]
        # Nothing has been published yet.
        assert _records(tmp_path, operation)[-1].event == "rollback_verified"
        backend.values[_CALDAV_KEY] = "someone-elses-new-secret"
        with pytest.raises(ValueError, match="^credential_sidecar_unprocessed$"):
            _recover(tmp_path, operation)
        if moved:
            for suffix in ("-wal", "-shm"):
                Path(str(live) + suffix).rename(tmp_path / ("moved" + suffix))
            with pytest.raises(ValueError, match="^target_changed$"):
                _recover(tmp_path, operation, "finish")
        else:
            assert _recover(tmp_path, operation, "finish") == "committed"
            assert not Path(str(live) + "-wal").exists()


@pytest.mark.parametrize(
    ("beside", "replayable"),
    [("missing", False), ("empty", False), ("frames", True), ("link", True)],
)
def test_wal_guard_does_not_follow_a_link(tmp_path, beside, replayable):
    """A linked WAL is refused, even when it points at an empty file."""
    from tldw_chatbook.Backup_Recovery.rollback_credentials import _has_replayable_wal

    wal = tmp_path / "calendar.db-wal"
    if beside == "link":
        (tmp_path / "elsewhere").touch()
        wal.symlink_to(tmp_path / "elsewhere")
    elif beside != "missing":
        wal.write_bytes(b"frames" if beside == "frames" else b"")
    assert _has_replayable_wal(tmp_path / "calendar.db", ()) is replayable


@pytest.mark.parametrize("behind_plan", [False, True])
def test_caldav_later_restore_remaps_account_inside_real_maintenance(
    tmp_path, monkeypatch, helper_resource_root, behind_plan
):
    """TASK-48343: staging under a held session runs the same rewrite.

    With ``behind_plan`` the replacement was finished after a rollback that could not
    write the keyring (TASK-49005).
    """
    from tldw_chatbook.Backup_Recovery import recovery_copies
    from tldw_chatbook.Backup_Recovery.later_rollback import preview_rollback

    with _caldav_case(
        tmp_path,
        monkeypatch,
        helper_resource_root,
        lambda source: _leave_calendar_wal(source, "empty"),
    ) as (plan, backend, live, replace):
        if behind_plan:
            operation = _interrupt_caldav(tmp_path, monkeypatch, replace)
            backend.values[_CALDAV_KEY] = "someone-elses-new-secret"
            with monkeypatch.context() as patch:
                _refuse_writes(patch, backend)
                with pytest.raises(
                    ValueError, match="^rollback_credential_value_changed$"
                ):
                    _recover(tmp_path, operation)
                assert _recover(tmp_path, operation, "finish") == "committed"
        else:
            operation = replace()
            backend.values[_CALDAV_KEY] = "someone-elses-new-secret"
        approved = preview_rollback(
            operation,
            control_root=tmp_path / "control",
            old_password=b"rollback",
            target=plan.target,
            cancel=Event(),
        )
        recovery_copies.rollback(
            operation,
            control_root=tmp_path / "control",
            old_password=b"rollback",
            new_password=b"new",
            cancel=Event(),
            approved_plan=approved,
        )
        _assert_caldav_remapped(backend, live)


def _assert_refused_without_writes(
    tmp_path, operation, backend, error="rollback_originals_unverified"
):
    """A refused rollback must leave no credential entry, journal row or copy."""
    values = dict(backend.values)
    copies = set(tmp_path.rglob("credential-candidate-*"))
    events = [row.event for row in _records(tmp_path, operation)]
    for _attempt in range(2):
        with pytest.raises(ValueError, match=f"^{error}$"):
            _recover(tmp_path, operation)
        assert backend.values == values
        assert set(tmp_path.rglob("credential-candidate-*")) == copies
        assert [row.event for row in _records(tmp_path, operation)] == events


@pytest.mark.parametrize(
    "damage", ["target", "neighbour", "retained", "neighbour_retained", "kept"]
)
def test_refused_server_rollback_writes_nothing(
    tmp_path, monkeypatch, helper_resource_root, damage
):
    """TASK-48617: check every reversal before planning or writing a credential.

    ``target`` is the published file whose reference would be remapped,
    ``neighbour`` a published file without credentials, ``retained`` and
    ``neighbour_retained`` their kept originals, and ``kept`` a file that the
    restore never replaced.
    """
    with _interrupted(
        tmp_path, monkeypatch, helper_resource_root, kept=damage == "kept"
    ) as (
        case,
        store,
        backend,
        targets,
        _original,
        operation,
    ):
        profile_provider(store).store_scoped_credential("peer", "api_key", "foreign")
        path = {"kept": case[5].with_name("kept.toml"), "target": targets}.get(
            damage, targets if damage == "retained" else case[5]
        )
        if damage.endswith("retained"):
            path = next(
                Path(row["retained"])
                for event in _records(tmp_path, operation)
                if event.event == "prepared"
                for row in event.evidence["artifacts"]
                if row["target"] == str(path)
            )
        before = path.stat()
        content = path.read_bytes()
        path.write_bytes(content + b"\n")
        _assert_refused_without_writes(
            tmp_path,
            operation,
            backend,
            "safety_source_changed"
            if damage == "kept"
            else "rollback_originals_unverified",
        )
        with pytest.raises(ValueError) as refused:
            _recover(tmp_path, operation, "finish")
        assert str(refused.value) != "rollback_direction_selected"
        # Undoing the outside change leaves both directions open again.
        path.write_bytes(content)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert _recover(tmp_path, operation, "finish") == "committed"


def test_rollback_refused_for_a_changed_directory_writes_nothing(
    tmp_path, monkeypatch, helper_resource_root
):
    """TASK-48617: a restored directory's own state is checked first as well."""
    with _interrupted(tmp_path, monkeypatch, helper_resource_root, tree=True) as (
        _case,
        store,
        backend,
        targets,
        _original,
        operation,
    ):
        profile_provider(store).store_scoped_credential("peer", "api_key", "foreign")
        before = targets.parent.stat()
        os.utime(targets.parent, ns=(before.st_atime_ns, 77_000_000_000))
        _assert_refused_without_writes(
            tmp_path, operation, backend, "directory_metadata_unproven"
        )
        # The change time cannot be put back, so Finish refuses the folder too.
        with pytest.raises(ValueError, match="^directory_metadata_unproven$"):
            _recover(tmp_path, operation, "finish")


def test_refused_caldav_rollback_writes_nothing(
    tmp_path, monkeypatch, helper_resource_root
):
    """TASK-48617: a real process changes the published calendar while pending."""

    def stopped(*args, **kwargs):
        raise KeyboardInterrupt("replacement interrupted")

    with _caldav_case(tmp_path, monkeypatch, helper_resource_root) as (
        _plan,
        backend,
        live,
        replace,
    ):
        with monkeypatch.context() as patch:
            patch.setattr(publication, "finalize_candidate", stopped)
            with pytest.raises(KeyboardInterrupt):
                replace()
        pending, _ = bootstrap._records(tmp_path / "bootstrap")
        operation = pending[0]["operation_id"]
        backend.values[_CALDAV_KEY] = "someone-elses-new-secret"
        content = live.read_bytes()
        _leave_calendar_wal(live, "empty")
        _assert_refused_without_writes(tmp_path, operation, backend)
        with pytest.raises(ValueError, match="^publication_objects_changed$"):
            _recover(tmp_path, operation, "finish")
        for suffix in ("-wal", "-shm"):
            Path(str(live) + suffix).unlink()
        live.write_bytes(content)
        assert _recover(tmp_path, operation, "finish") == "committed"


@pytest.mark.parametrize("missing", [False, True])
def test_a_missing_folder_does_not_prove_the_target_is_absent(tmp_path, missing):
    """TASK-48617: the folder may be on a drive that is not connected."""
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery.journal import _Object, observe_artifact
    from tldw_chatbook.Backup_Recovery.rollback_credentials import _clearing_move

    retained = tmp_path / "retained"
    retained.write_bytes(b"original")
    parent = tmp_path / "folder"
    if not missing:
        parent.mkdir(mode=0o700)
    item = SimpleNamespace(
        logical_id="item",
        target=str(parent / "target"),
        candidate=None,
        retained=str(retained),
        previous_metadata=_Object.model_validate(
            observe_artifact(retained, metadata=True)
        ),
    )
    if missing:
        with pytest.raises(ValueError, match="^rollback_originals_unverified$"):
            _clearing_move(item, ())
    else:
        assert _clearing_move(item, ()) is None


@pytest.mark.parametrize(
    ("step", "damaged"),
    [
        ("unpublish", False),
        ("unpublish", True),
        ("unpublish", "kept"),
        ("credential_unpublish", False),
    ],
)
def test_resumed_rollback_checks_the_target_left_by_an_interrupted_move(
    tmp_path, monkeypatch, helper_resource_root, step, damaged
):
    """TASK-48617: an absent target resumes; a foreign file there plans nothing.

    ``credential_unpublish`` stops while moving an older plan's copy away, and
    ``kept`` changes a file that the restore never replaced instead.
    """
    with _interrupted(
        tmp_path,
        monkeypatch,
        helper_resource_root,
        second=True,
        kept=damaged == "kept",
    ) as (
        case,
        store,
        backend,
        targets,
        _original,
        operation,
    ):
        provider = profile_provider(store)
        provider.store_scoped_credential("peer", "api_key", "first-foreign")
        if step == "credential_unpublish":
            append = Journal._append

            def stopped(self, parent, event, evidence):
                append(self, parent, event, evidence)
                if event == "rollback_activation_recorded":
                    raise KeyboardInterrupt("first plan is live")

            with monkeypatch.context() as patch:
                patch.setattr(Journal, "_append", stopped)
                with pytest.raises(KeyboardInterrupt):
                    _recover(tmp_path, operation)
            provider.store_scoped_credential("second", "api_key", "second-foreign")
        move = publication._reverse_native_move

        def interrupted(intent):
            move(intent)
            if intent.step == step and intent.source.path == str(targets):
                raise KeyboardInterrupt("target moved away")

        with monkeypatch.context() as patch:
            patch.setattr(publication, "_reverse_native_move", interrupted)
            with pytest.raises(KeyboardInterrupt):
                _recover(tmp_path, operation)
        assert not targets.exists()
        plans = sum(
            row.event == "rollback_credentials_planned"
            for row in _records(tmp_path, operation)
        )
        if damaged:
            # Settle the interrupted move first; it must not see the new file.
            with monkeypatch.context() as patch:
                patch.setattr(
                    "tldw_chatbook.Backup_Recovery.rollback_credentials"
                    ".prepare_credentials",
                    lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()),
                )
                with pytest.raises(KeyboardInterrupt):
                    _recover(tmp_path, operation)
            # This rollback would now need a second credential plan.
            provider.store_scoped_credential("second", "api_key", "second-foreign")
            if damaged == "kept":
                case[5].with_name("kept.toml").write_bytes(b"[state]\nselection=18\n")
                _assert_refused_without_writes(
                    tmp_path, operation, backend, "safety_source_changed"
                )
                return
            targets.write_text('{"targets":[]}')
            targets.chmod(0o600)
            _assert_refused_without_writes(tmp_path, operation, backend)
            targets.unlink()
            return
        assert _recover(tmp_path, operation) == "rolled_back"
        rows = _records(tmp_path, operation)
        assert plans == sum(row.event == "rollback_credentials_planned" for row in rows)
        assert [
            provider._get_credential_secret(
                row["server_id"], row["auth_reference"].removeprefix("keyring:")
            )
            for row in json.loads(targets.read_bytes())["targets"]
        ] == ["current-shared-secret", "second-captured-secret"]


def test_resumed_rollback_ignores_the_emptied_copy_folder(
    tmp_path, monkeypatch, helper_resource_root
):
    """TASK-48617: with the remapped copy in place, no move needs its old folder."""
    with _interrupted(tmp_path, monkeypatch, helper_resource_root) as (
        _case,
        store,
        _backend,
        _targets,
        _original,
        operation,
    ):
        profile_provider(store).store_scoped_credential("peer", "api_key", "foreign")
        append = Journal._append

        def stopped(self, parent, event, evidence):
            append(self, parent, event, evidence)
            if event == "originals_validated":
                raise KeyboardInterrupt("copy is live")

        with monkeypatch.context() as patch:
            patch.setattr(Journal, "_append", stopped)
            with pytest.raises(KeyboardInterrupt):
                _recover(tmp_path, operation)
        (folder,) = tmp_path.rglob("credential-candidate-*")
        folder.rmdir()
        assert _recover(tmp_path, operation) == "rolled_back"


def _offered(tmp_path, operation):
    """The actions the recovery screen shows for one interrupted operation."""
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    service = RecoveryService(tmp_path / "control")
    try:
        return service.status(operation)["actions"]
    finally:
        service.close()


def _interrupt_caldav(tmp_path, monkeypatch, run):
    """Stop a CalDAV Replace after publication and return its operation."""

    def stopped(*args, **kwargs):
        raise KeyboardInterrupt("replacement interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(publication, "finalize_candidate", stopped)
        with pytest.raises(KeyboardInterrupt):
            run()
    pending, _ = bootstrap._records(tmp_path / "bootstrap")
    return pending[0]["operation_id"]


@contextmanager
def _changed_password(tmp_path, monkeypatch, helper, kind):
    """Interrupt a published Replace, then change the password it had saved."""
    if kind == "server":
        with _interrupted(tmp_path, monkeypatch, helper) as (
            _case,
            store,
            backend,
            _targets,
            _original,
            operation,
        ):
            profile_provider(store).store_scoped_credential(
                "peer", "api_key", "foreign"
            )
            yield backend, operation
        return
    with _caldav_case(tmp_path, monkeypatch, helper) as (_plan, backend, _live, run):
        operation = _interrupt_caldav(tmp_path, monkeypatch, run)
        backend.values[_CALDAV_KEY] = "someone-elses-new-secret"
        yield backend, operation


def _refuse_writes(patch, backend, stop="all"):
    """Fail keyring writes; reads keep working.

    ``index`` refuses only the server store's own index, which follows each
    value, and ``second`` every password after the first.
    """
    write, stored = backend.set_password, []

    def refused(service, username, value):
        index = username.startswith("__credential_refs__")
        if stop == "all" or (index if stop == "index" else stored and not index):
            raise RuntimeError("keyring is read-only")
        if not index:
            stored.append(username)
        write(service, username, value)

    patch.setattr(backend, "set_password", refused)


def _planned_purposes(rows):
    return {
        scope["purpose"]
        for row in rows
        if row.event == "rollback_credentials_planned"
        for scope in row.evidence["scopes"].values()
    }


@pytest.mark.parametrize("kind", ["server", "caldav"])
@pytest.mark.parametrize("way_out", ["finish", "rollback"])
def test_unwritable_keyring_leaves_both_ways_out(
    tmp_path, monkeypatch, helper_resource_root, kind, way_out
):
    """TASK-49005: a planned credential that was never written selects nothing."""
    with _changed_password(tmp_path, monkeypatch, helper_resource_root, kind) as (
        backend,
        operation,
    ):
        values = dict(backend.values)
        with monkeypatch.context() as patch:
            _refuse_writes(patch, backend)
            for _attempt in range(2):
                with pytest.raises(
                    ValueError, match="^rollback_credential_value_changed$"
                ):
                    _recover(tmp_path, operation)
                assert backend.values == values
                events = [row.event for row in _records(tmp_path, operation)]
                assert events.count("rollback_credentials_planned") == 1
                assert events[-1] == "rollback_credentials_planned"
                assert _offered(tmp_path, operation) == ("finish", "rollback")
            if way_out == "finish":
                # The keyring still refuses writes: Finish needs none by now.
                assert _recover(tmp_path, operation, "finish") == "committed"
                assert backend.values == values
                assert len(installation_client_id()) == 32
        if way_out == "rollback":
            assert _recover(tmp_path, operation) == "rolled_back"
            rows = _records(tmp_path, operation)
            (purpose,) = _planned_purposes(rows)
            assert any(purpose in name for _service, name in set(backend.values))
        assert _records(tmp_path, operation)[-1].event == (
            "committed" if way_out == "finish" else "rolled_back"
        )
        assert bootstrap.startup_permission(
            tmp_path / "live" / "config.toml", tmp_path / "bootstrap"
        )[0]


@pytest.mark.parametrize(
    ("stop", "way_out"),
    [
        ("index", "finish"),
        ("second", "finish"),
        ("killed", "finish"),
        ("index", "rollback"),
        ("second", "rollback"),
    ],
)
def test_partial_credential_write_leaves_both_ways_out(
    tmp_path, monkeypatch, helper_resource_root, stop, way_out
):
    """TASK-49005: a journal row names the new entry, so Finish may leave it.

    ``index`` stores the first value and then refuses its index, ``second``
    refuses the second password, and ``killed`` stops between the write and its
    receipt.
    """
    with _interrupted(tmp_path, monkeypatch, helper_resource_root, second=True) as (
        _case,
        store,
        backend,
        targets,
        _original,
        operation,
    ):
        provider = profile_provider(store)
        provider.store_scoped_credential("peer", "api_key", "first-foreign")
        provider.store_scoped_credential("second", "api_key", "second-foreign")
        published = targets.read_bytes()
        with monkeypatch.context() as patch:
            if stop == "killed":
                append = Journal._append

                def killed(self, parent, event, evidence):
                    if event == "rollback_credential_applied":
                        raise KeyboardInterrupt("value written, receipt missing")
                    append(self, parent, event, evidence)

                patch.setattr(Journal, "_append", killed)
                with pytest.raises(KeyboardInterrupt):
                    _recover(tmp_path, operation)
            else:
                _refuse_writes(patch, backend, stop)
                with pytest.raises(
                    ValueError, match="^rollback_credential_value_changed$"
                ):
                    _recover(tmp_path, operation)
        rows = _records(tmp_path, operation)
        applied = sum(row.event == "rollback_credential_applied" for row in rows)
        assert applied == (stop == "second")
        written = {
            purpose
            for purpose in _planned_purposes(rows)
            for server in ("peer", "second")
            if provider._get_credential_secret(server, purpose) is not None
        }
        assert len(written) == 1
        assert targets.read_bytes() == published
        # The journal itself refuses to select a rollback with a password missing.
        journal = Journal(tmp_path / "control", operation)
        with (
            journal._locked(exclusive=True) as parent,
            pytest.raises(
                ValueError, match="^rollback_credential_application_incomplete$"
            ),
        ):
            journal._append(parent, "rollback_started", {})
        assert _offered(tmp_path, operation) == ("finish", "rollback")
        if way_out == "rollback":
            assert _recover(tmp_path, operation) == "rolled_back"
            assert _planned_purposes(_records(tmp_path, operation)) == (
                _planned_purposes(rows)
            )
            assert [
                provider._get_credential_secret(
                    row["server_id"], row["auth_reference"].removeprefix("keyring:")
                )
                for row in json.loads(targets.read_bytes())["targets"]
            ] == ["current-shared-secret", "second-captured-secret"]
            return
        assert _recover(tmp_path, operation, "finish") == "committed"
        assert targets.read_bytes() == published
        # The unused entry is still named by the committed operation's journal.
        assert written <= _planned_purposes(_records(tmp_path, operation))


@pytest.mark.parametrize(
    ("boundary", "rejected"),
    [
        ("credential_applied", False),
        ("credentials_completed", False),
        ("artifact_retired", False),
        ("artifact_retired", True),
        ("installed_validated", False),
        ("activation_recorded", False),
    ],
)
def test_finish_resumes_publication_past_a_recorded_credential_plan(
    tmp_path, monkeypatch, helper_resource_root, boundary, rejected
):
    """TASK-49005: forward moves and receipts may follow the plan rows.

    With ``rejected`` the finished data fails its last check, so Finish itself
    rolls back and must reuse the recorded plan.
    """
    with replacement_case(tmp_path, monkeypatch, prepared=False) as case:
        monkeypatch.setattr(
            crypto, "_package_resource_root", lambda: helper_resource_root
        )
        candidate, plan, store, backend, targets = _credential_candidate(
            case, tmp_path, monkeypatch
        )
        append = Journal._append

        def stopped(self, parent, event, evidence):
            append(self, parent, event, evidence)
            if event == boundary:
                raise KeyboardInterrupt("forward progress recorded")

        with monkeypatch.context() as patch:
            patch.setattr(Journal, "_append", stopped)
            with pytest.raises(KeyboardInterrupt):
                replacement.replace(
                    plan,
                    candidate,
                    control_root=tmp_path / "control",
                    rollback_password=b"rollback",
                    cancel=Event(),
                )
        pending, _ = bootstrap._records(tmp_path / "bootstrap")
        operation = pending[0]["operation_id"]
        profile_provider(store).store_scoped_credential("peer", "api_key", "foreign")
        with monkeypatch.context() as patch:
            _refuse_writes(patch, backend)
            with pytest.raises(ValueError, match="^rollback_credential_value_changed$"):
                _recover(tmp_path, operation)
        if rejected:

            def reject(*args, **kwargs):
                raise ValueError("installed validation rejection")

            with monkeypatch.context() as patch:
                patch.setattr(publication, "_validate_installed", reject)
                with monkeypatch.context() as unwritable:
                    _refuse_writes(unwritable, backend)
                    with pytest.raises(
                        ValueError, match="^rollback_credential_value_changed$"
                    ):
                        _recover(tmp_path, operation, "finish")
                assert _offered(tmp_path, operation) == ("finish", "rollback")
                with pytest.raises(ValueError, match="^replacement_rolled_back$"):
                    _recover(tmp_path, operation, "finish")
        else:
            assert _recover(tmp_path, operation, "finish") == "committed"
        rows = _records(tmp_path, operation)
        events = [row.event for row in rows]
        assert events.count("rollback_credentials_planned") == 1
        planned = events.index("rollback_credentials_planned")
        assert boundary in events[:planned]
        assert events[-1] == ("rolled_back" if rejected else "committed")
        (purpose,) = _planned_purposes(rows)
        assert (
            json.loads(targets.read_bytes())["targets"][0]["auth_reference"]
            == "keyring:" + purpose
        ) is rejected


@pytest.mark.parametrize("boundary", ["rollback_verified", "credential_intended"])
def test_unwritable_keyring_before_own_passwords_leaves_rollback_for_later(
    tmp_path, monkeypatch, helper_resource_root, boundary
):
    """TASK-49005: both ways refuse here, but no file moved and rollback still works."""
    with replacement_case(tmp_path, monkeypatch, prepared=False) as case:
        monkeypatch.setattr(
            crypto, "_package_resource_root", lambda: helper_resource_root
        )
        candidate, plan, store, backend, targets = _credential_candidate(
            case, tmp_path, monkeypatch
        )
        append = Journal._append

        def stopped(self, parent, event, evidence):
            append(self, parent, event, evidence)
            if event == boundary:
                raise KeyboardInterrupt("own passwords not written yet")

        with monkeypatch.context() as patch:
            patch.setattr(Journal, "_append", stopped)
            with pytest.raises(KeyboardInterrupt):
                replacement.replace(
                    plan,
                    candidate,
                    control_root=tmp_path / "control",
                    rollback_password=b"rollback",
                    cancel=Event(),
                )
        pending, _ = bootstrap._records(tmp_path / "bootstrap")
        operation = pending[0]["operation_id"]
        profile_provider(store).store_scoped_credential("peer", "api_key", "foreign")
        original = targets.read_bytes()
        with monkeypatch.context() as patch:
            _refuse_writes(patch, backend)
            with pytest.raises(ValueError, match="^rollback_credential_value_changed$"):
                _recover(tmp_path, operation)
            with pytest.raises(ValueError, match="^credential_scope_changed$"):
                _recover(tmp_path, operation, "finish")
        assert targets.read_bytes() == original
        assert _offered(tmp_path, operation) == ("finish", "rollback")
        assert _recover(tmp_path, operation) == "rolled_back"


@pytest.mark.parametrize("waited", [False, True])
def test_finish_is_closed_once_the_rollback_has_started(
    tmp_path, monkeypatch, helper_resource_root, waited
):
    """TASK-49005: from here on files move back, so only a rollback may go on.

    With ``waited`` the rollback starts while Finish waits for its turn, after
    Finish first read the journal.
    """
    with _changed_password(tmp_path, monkeypatch, helper_resource_root, "server") as (
        _backend,
        operation,
    ):
        append = Journal._append

        def stopped(self, parent, event, evidence):
            append(self, parent, event, evidence)
            if event == "rollback_started":
                raise KeyboardInterrupt("direction recorded")

        def start_rollback():
            with monkeypatch.context() as patch:
                patch.setattr(Journal, "_append", stopped)
                with pytest.raises(KeyboardInterrupt):
                    _recover(tmp_path, operation)

        with monkeypatch.context() as patch:
            if waited:
                authority = control_records._existing_admission_authority

                def overtaken(root):
                    patch.setattr(
                        control_records, "_existing_admission_authority", authority
                    )
                    start_rollback()
                    return authority(root)

                patch.setattr(
                    control_records, "_existing_admission_authority", overtaken
                )
            else:
                start_rollback()
            with pytest.raises(ValueError, match="^rollback_direction_selected$"):
                _recover(tmp_path, operation, "finish")
        assert _offered(tmp_path, operation) == ("rollback",)
        assert _recover(tmp_path, operation) == "rolled_back"
